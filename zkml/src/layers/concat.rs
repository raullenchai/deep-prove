use multilinear_extensions::mle::{IntoMLE, MultilinearExtension};
use serde::de::DeserializeOwned;

use anyhow::ensure;
use ff_ext::ExtensionField;
use mpcs::PolynomialCommitmentScheme;
use serde::{Deserialize, Serialize};
use transcript::Transcript;

use std::marker::PhantomData;

use crate::{
    Claim, Element, Prover, ScalingFactor, ScalingStrategy, Tensor,
    iop::{
        context::ContextAux,
        verifier::Verifier,
    },
    layers::{
        LayerCtx, LayerProof,
        provable::{
            Evaluate, NodeId, OpInfo, PadOp, ProvableOp, ProveInfo, QuantizeOp, QuantizeOutput,
            VerifiableCtx,
        },
    },
    model::StepData,
    padding::{PaddingMode, ShapeData, ShapeInfo},
    tensor::{Number, Shape},
    iop::context::ShapeStep,
};

use super::provable::LayerOut;

/// Concat layer: concatenates two tensors along the first (channel) axis.
///
/// Input shapes: [C1, H, W] and [C2, H, W] → Output: [C1+C2, H, W]
///
/// Proving uses binary MLE decomposition:
/// Both inputs are padded to the same size 2^{k-1}, output is 2^k.
/// f_out(r_0, r_rest) = (1-r_0) * f_in1(r_rest) + r_0 * f_in2(r_rest)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Concat<N> {
    _marker: PhantomData<N>,
}

/// Context for Concat layer proving
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConcatCtx {
    node_id: NodeId,
}

/// Proof for Concat layer
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConcatProof<E> {
    left_eval: E,
    right_eval: E,
}

impl<N: Number> Default for Concat<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<N: Number> Concat<N> {
    pub fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl Concat<Element> {
    pub(crate) fn prove_step<A: AsRef<Tensor<E>>, E: ExtensionField>(
        &self,
        _node_id: NodeId,
        last_claims: Vec<&Claim<E>>,
        inputs: &[A],
    ) -> anyhow::Result<(Vec<Claim<E>>, ConcatProof<E>)> {
        ensure!(last_claims.len() == 1, "Concat expects 1 output claim");
        ensure!(inputs.len() == 2, "Concat expects 2 inputs");

        let last_claim = last_claims[0];

        // MLE variable ordering: point[0] = LSB, point[n-1] = MSB.
        // Output data is [left_half | right_half], so the MSB (last variable)
        // selects between halves:
        //   f_out(r_0, ..., r_{n-1}) = (1-r_{n-1}) * f_left(r_0,...,r_{n-2})
        //                            + r_{n-1}     * f_right(r_0,...,r_{n-2})
        let n = last_claim.point.len();
        ensure!(n >= 1, "Concat: claim point must have at least 1 variable");
        let r_selector = last_claim.point[n - 1]; // MSB selects left/right half
        let r_rest = &last_claim.point[..n - 1];  // remaining variables

        let left_data = inputs[0].as_ref().get_data();
        let right_data = inputs[1].as_ref().get_data();
        let max_pad = left_data.len().max(right_data.len());

        let left_eval = if left_data.len() == max_pad {
            left_data.to_vec().into_mle().evaluate(r_rest)
        } else {
            let mut padded = left_data.to_vec();
            padded.resize(max_pad, E::ZERO);
            padded.into_mle().evaluate(r_rest)
        };
        let right_eval = if right_data.len() == max_pad {
            right_data.to_vec().into_mle().evaluate(r_rest)
        } else {
            let mut padded = right_data.to_vec();
            padded.resize(max_pad, E::ZERO);
            padded.into_mle().evaluate(r_rest)
        };

        let output_claims = vec![
            Claim::new(r_rest.to_vec(), left_eval),
            Claim::new(r_rest.to_vec(), right_eval),
        ];

        let proof = ConcatProof {
            left_eval,
            right_eval,
        };

        Ok((output_claims, proof))
    }
}

impl Evaluate<f32> for Concat<f32> {
    fn evaluate<E: ExtensionField>(
        &self,
        inputs: &[&Tensor<f32>],
        _unpadded_input_shapes: Vec<Shape>,
    ) -> anyhow::Result<LayerOut<f32, E>> {
        ensure!(inputs.len() == 2, "Concat expects 2 inputs");
        let shape0 = inputs[0].get_shape();
        let shape1 = inputs[1].get_shape();

        ensure!(
            shape0.len() == shape1.len(),
            "Concat inputs must have same number of dimensions: {:?} vs {:?}",
            shape0,
            shape1
        );

        // Determine concat axis: axis=0 for 3D [C,H,W], axis=1 for 4D [N,C,H,W]
        let concat_axis = if shape0.len() == 4 { 1 } else { 0 };

        // All dims except the concat axis must match
        for (i, (&d0, &d1)) in shape0.iter().zip(shape1.iter()).enumerate() {
            if i != concat_axis {
                ensure!(
                    d0 == d1,
                    "Concat: dimension {} must match: {} vs {} (shapes {:?} vs {:?})",
                    i, d0, d1, shape0, shape1
                );
            }
        }

        // Build output shape
        let mut new_shape_vec = shape0.to_vec();
        new_shape_vec[concat_axis] = shape0[concat_axis] + shape1[concat_axis];
        let new_shape = Shape::from(new_shape_vec);

        // For channel-axis concat, we need to interleave the data properly
        // Data layout is row-major: [N, C, H, W] or [C, H, W]
        let spatial_size: usize = shape0[concat_axis + 1..].iter().product();
        let c0 = shape0[concat_axis];
        let c1 = shape1[concat_axis];
        let batch_size: usize = shape0[..concat_axis].iter().product();

        let data0 = inputs[0].get_data();
        let data1 = inputs[1].get_data();

        let mut data = Vec::with_capacity((c0 + c1) * spatial_size * batch_size);
        for b in 0..batch_size {
            let offset0 = b * c0 * spatial_size;
            data.extend_from_slice(&data0[offset0..offset0 + c0 * spatial_size]);
            let offset1 = b * c1 * spatial_size;
            data.extend_from_slice(&data1[offset1..offset1 + c1 * spatial_size]);
        }

        let result = Tensor::new(new_shape, data);
        Ok(LayerOut::from_vec(vec![result]))
    }
}

impl Evaluate<Element> for Concat<Element> {
    fn evaluate<E: ExtensionField>(
        &self,
        inputs: &[&Tensor<Element>],
        _unpadded_input_shapes: Vec<Shape>,
    ) -> anyhow::Result<LayerOut<Element, E>> {
        ensure!(inputs.len() == 2, "Concat expects 2 inputs");

        let len0 = inputs[0].get_data().len();
        let len1 = inputs[1].get_data().len();
        let max_pad = len0.max(len1);

        // Build output: [input1 padded to max_pad | input2 padded to max_pad]
        let mut data = Vec::with_capacity(2 * max_pad);
        data.extend_from_slice(inputs[0].get_data());
        data.resize(max_pad, Element::default()); // zero-pad first half
        data.extend_from_slice(inputs[1].get_data());
        data.resize(2 * max_pad, Element::default()); // zero-pad second half

        // Determine output shape: 3D spatial when inputs are 3D/4D, flat otherwise
        let shape0 = inputs[0].get_shape();
        let out_shape = if shape0.len() >= 3 {
            let shape1 = inputs[1].get_shape();
            concat_padded_output(&[shape0, shape1])
        } else {
            Shape::from(vec![2 * max_pad])
        };

        let result = Tensor::new(out_shape, data);
        Ok(LayerOut::from_vec(vec![result]))
    }
}

/// Compute the concat axis: 0 for 3D [C,H,W], 1 for 4D [N,C,H,W]
fn concat_axis(shape: &Shape) -> usize {
    if shape.len() == 4 { 1 } else { 0 }
}

/// Compute padded output shape for Concat in Padding mode.
/// For 3D/4D spatial inputs: returns 3D [2*max_C, H, W] maintaining spatial structure.
/// For other shapes: falls back to flat [2*max_pad].
fn concat_padded_output(input_shapes: &[Shape]) -> Shape {
    let s0 = &input_shapes[0];
    let s1 = &input_shapes[1];
    match s0.len() {
        3 => {
            let (c0, h, w) = (s0[0], s0[1], s0[2]);
            let c1 = s1[0];
            let max_c = c0.max(c1);
            Shape::from(vec![2 * max_c, h, w])
        }
        4 => {
            let (c0, h, w) = (s0[1], s0[2], s0[3]);
            let c1 = s1[1];
            let max_c = c0.max(c1);
            Shape::from(vec![2 * max_c, h, w])
        }
        _ => {
            let p0 = s0.product();
            let p1 = s1.product();
            let max_pad = p0.max(p1);
            Shape::from(vec![2 * max_pad])
        }
    }
}

impl<N: Number> OpInfo for Concat<N> {
    fn output_shapes(&self, input_shapes: &[Shape], padding_mode: PaddingMode) -> Vec<Shape> {
        assert!(
            input_shapes.len() == 2,
            "Concat expects 2 input shapes, got {}",
            input_shapes.len()
        );

        match padding_mode {
            PaddingMode::NoPadding => {
                let shape0 = &input_shapes[0];
                let shape1 = &input_shapes[1];
                let axis = concat_axis(shape0);
                let mut s = shape0.to_vec();
                s[axis] = shape0[axis] + shape1[axis];
                vec![Shape::from(s)]
            }
            PaddingMode::Padding => {
                vec![concat_padded_output(input_shapes)]
            }
        }
    }

    fn num_outputs(&self, _num_inputs: usize) -> usize {
        1
    }

    fn describe(&self) -> String {
        "Concat".to_string()
    }

    fn is_provable(&self) -> bool {
        true
    }
}

impl OpInfo for ConcatCtx {
    fn output_shapes(&self, input_shapes: &[Shape], padding_mode: PaddingMode) -> Vec<Shape> {
        match padding_mode {
            PaddingMode::NoPadding => {
                let shape0 = &input_shapes[0];
                let shape1 = &input_shapes[1];
                let axis = concat_axis(shape0);
                let mut s = shape0.to_vec();
                s[axis] = shape0[axis] + shape1[axis];
                vec![Shape::from(s)]
            }
            PaddingMode::Padding => {
                vec![concat_padded_output(input_shapes)]
            }
        }
    }

    fn num_outputs(&self, _num_inputs: usize) -> usize {
        1
    }

    fn describe(&self) -> String {
        "Concat".to_string()
    }

    fn is_provable(&self) -> bool {
        true
    }
}

impl<E> ProveInfo<E> for Concat<Element>
where
    E: ExtensionField,
    E::BaseField: Serialize + DeserializeOwned,
    E: Serialize + DeserializeOwned,
{
    fn step_info(
        &self,
        id: NodeId,
        aux: ContextAux,
    ) -> anyhow::Result<(LayerCtx<E>, ContextAux)> {
        let ctx = ConcatCtx { node_id: id };
        Ok((LayerCtx::Concat(ctx), aux))
    }
}

impl PadOp for Concat<Element> {
    fn pad_node(self, si: &mut ShapeInfo) -> anyhow::Result<Self>
    where
        Self: Sized,
    {
        ensure!(
            si.shapes.len() == 2,
            "Concat expects 2 input shapes, got {}",
            si.shapes.len()
        );

        let unpadded_input_shapes = si.unpadded_input_shapes();
        let padded_input_shapes = si.padded_input_shapes();

        // Compute output shapes
        let unpadded_output =
            self.output_shapes(&unpadded_input_shapes, PaddingMode::NoPadding);
        let padded_output =
            self.output_shapes(&padded_input_shapes, PaddingMode::Padding);

        ensure!(
            unpadded_output.len() == 1 && padded_output.len() == 1,
            "Concat must produce exactly 1 output"
        );

        // Replace si with output shapes (pattern from pad_concat_mat_mul)
        si.shapes = vec![ShapeData {
            input_shape_padded: padded_output[0].clone(),
            ignore_garbage_pad: None,
            input_shape_og: unpadded_output[0].clone(),
        }];

        Ok(self)
    }
}

impl QuantizeOp for Concat<f32> {
    type QuantizedOp = Concat<Element>;

    fn quantize_op<S: ScalingStrategy>(
        self,
        _data: &S::AuxData,
        _node_id: NodeId,
        input_scaling: &[ScalingFactor],
    ) -> anyhow::Result<QuantizeOutput<Self::QuantizedOp>> {
        // Concat doesn't perform arithmetic — just pass through the first input's scaling
        let output_scaling = input_scaling[0];
        Ok(QuantizeOutput::new(
            Concat::<Element>::new(),
            vec![output_scaling],
        ))
    }
}

impl<E, PCS> ProvableOp<E, PCS> for Concat<Element>
where
    E: ExtensionField,
    E::BaseField: Serialize + DeserializeOwned,
    E: Serialize + DeserializeOwned,
    PCS: PolynomialCommitmentScheme<E>,
{
    type Ctx = ConcatCtx;

    fn prove<T>(
        &self,
        node_id: NodeId,
        _ctx: &Self::Ctx,
        last_claims: Vec<&Claim<E>>,
        step_data: &StepData<E, E>,
        prover: &mut Prover<E, T, PCS>,
    ) -> anyhow::Result<Vec<Claim<E>>>
    where
        T: Transcript<E>,
    {
        let (output_claims, proof) =
            self.prove_step(node_id, last_claims, &step_data.inputs)?;

        prover.push_proof(node_id, LayerProof::Concat(proof));
        Ok(output_claims)
    }
}

impl<E, PCS> VerifiableCtx<E, PCS> for ConcatCtx
where
    E: ExtensionField,
    E::BaseField: Serialize + DeserializeOwned,
    E: Serialize + DeserializeOwned,
    PCS: PolynomialCommitmentScheme<E>,
{
    type Proof = ConcatProof<E>;

    fn verify<T: Transcript<E>>(
        &self,
        proof: &Self::Proof,
        last_claims: &[&Claim<E>],
        _verifier: &mut Verifier<E, T, PCS>,
        _shape_step: &ShapeStep,
    ) -> anyhow::Result<Vec<Claim<E>>> {
        ensure!(last_claims.len() == 1, "Concat expects 1 output claim");
        let last_claim = last_claims[0];

        let n = last_claim.point.len();
        ensure!(n >= 1, "Concat: claim point must have at least 1 variable");

        // MSB (last variable) selects between left/right half
        let r_selector = last_claim.point[n - 1];
        let r_rest = &last_claim.point[..n - 1];

        // Verify: (1-r_selector)*left_eval + r_selector*right_eval == output_eval
        let one = E::ONE;
        let computed = (one - r_selector) * proof.left_eval + r_selector * proof.right_eval;
        ensure!(
            computed == last_claim.eval,
            "Concat verification failed"
        );

        // Return claims for both inputs at the truncated point
        Ok(vec![
            Claim::new(r_rest.to_vec(), proof.left_eval),
            Claim::new(r_rest.to_vec(), proof.right_eval),
        ])
    }

    fn verify_input_claim<A: AsRef<Tensor<E>>>(
        &self,
        inputs: &[A],
        claims: &[&Claim<E>],
    ) -> anyhow::Result<()> {
        ensure!(
            inputs.len() == claims.len(),
            "number of input tensors and claims must be the same"
        );

        // When inputs have different sizes, the smaller one was zero-padded
        // to max_pad during proving. We must do the same here so the MLE
        // has enough variables to match the claim point.
        let max_pad = inputs
            .iter()
            .map(|input| input.as_ref().get_data().len())
            .max()
            .unwrap_or(0);

        for (i, (input, claim)) in inputs.iter().zip(claims).enumerate() {
            let data = input.as_ref().get_data();
            let computed = if data.len() < max_pad {
                let mut padded = data.to_vec();
                padded.resize(max_pad, E::ZERO);
                padded.into_mle().evaluate(&claim.point)
            } else {
                data.into_mle().evaluate(&claim.point)
            };
            ensure!(
                computed == claim.eval,
                "input claim {:?} is incorrect, computed: {:?}, given: {:?}",
                i,
                computed,
                claim.eval,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod test {
    use ff_ext::GoldilocksExt2;

    use crate::{
        Element,
        layers::Layer,
        model::{Model, test::prove_model},
    };

    use super::*;

    #[test]
    fn test_concat_proving() {
        let input_shape1 = Shape::from(vec![2, 4]);
        let input_shape2 = Shape::from(vec![2, 4]);

        for _ in 0..10 {
            let mut model = Model::new_from_input_shapes(
                vec![input_shape1.clone(), input_shape2.clone()],
                PaddingMode::NoPadding,
            );
            let concat = Concat::new();
            let _ = model
                .add_consecutive_layer(Layer::Concat(concat), None)
                .unwrap();
            model.route_output(None).unwrap();
            model.describe();
            prove_model(model).unwrap();
        }
    }

    #[test]
    fn test_concat_different_channels() {
        // Test with different channel counts
        let input_shape1 = Shape::from(vec![3, 4]);
        let input_shape2 = Shape::from(vec![5, 4]);

        for _ in 0..10 {
            let mut model = Model::new_from_input_shapes(
                vec![input_shape1.clone(), input_shape2.clone()],
                PaddingMode::NoPadding,
            );
            let concat = Concat::new();
            let _ = model
                .add_consecutive_layer(Layer::Concat(concat), None)
                .unwrap();
            model.route_output(None).unwrap();
            model.describe();
            prove_model(model).unwrap();
        }
    }
}
