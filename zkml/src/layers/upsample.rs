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

/// Nearest-neighbor 2x Upsample layer.
///
/// Input [C, H, W] → Output [C, 2H, 2W]
///
/// Uses spatial layout (same as Conv/MaxPool). In MLE terms, the
/// nearest-neighbor replication introduces 2 "don't care" bits:
/// - bit 0 (LSB of width index)
/// - bit log2(output_W) (LSB of height index)
///
/// These bits drop out of the MLE evaluation:
///   f_out(r) = f_in(r with replication bits removed)
///
/// The proof is empty — just a deterministic point transformation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Upsample<N> {
    _marker: PhantomData<N>,
}

/// Context for Upsample layer proving.
/// Stores the padded output width (needed to locate the height replication bit).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpsampleCtx {
    node_id: NodeId,
    /// log2 of padded output width — position of height replication bit
    w_bits: usize,
}

/// Proof for Upsample layer — empty, no data needed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsampleProof;

impl<N: Number> Default for Upsample<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<N: Number> Upsample<N> {
    pub fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

/// Extract (C, H, W) from a shape that may be 3D [C,H,W] or 4D [N,C,H,W].
fn extract_chw(shape: &Shape) -> anyhow::Result<(usize, usize, usize)> {
    match shape.len() {
        3 => Ok((shape[0], shape[1], shape[2])),
        4 => Ok((shape[1], shape[2], shape[3])),
        _ => anyhow::bail!(
            "Upsample expects 3D [C,H,W] or 4D [N,C,H,W] input, got {:?}",
            shape
        ),
    }
}

/// Build the output shape for nearest-neighbor 2x upsample, preserving dimensionality.
fn upsample_output_shape(shape: &Shape) -> Shape {
    match shape.len() {
        3 => Shape::from(vec![shape[0], 2 * shape[1], 2 * shape[2]]),
        4 => Shape::from(vec![shape[0], shape[1], 2 * shape[2], 2 * shape[3]]),
        _ => panic!("Upsample expects 3D or 4D input, got {:?}", shape),
    }
}

/// Compute the padded 3D output shape for Upsample.
/// Input [C, H, W] (each pow2) → Output [C, 2H, 2W] (each pow2 since 2*pow2 = pow2).
fn upsample_padded_shape(shape: &Shape) -> Shape {
    let (c, h, w) = extract_chw(shape).expect("Upsample: invalid padded input shape");
    Shape::from(vec![c, 2 * h, 2 * w])
}

/// Remove 2 replication bits from a claim point.
/// Bit 0 is the width replication bit.
/// Bit w_bits is the height replication bit.
fn remove_replication_bits<E: ExtensionField>(point: &[E], w_bits: usize) -> Vec<E> {
    let mut result = Vec::with_capacity(point.len() - 2);
    for (i, &r) in point.iter().enumerate() {
        if i != 0 && i != w_bits {
            result.push(r);
        }
    }
    result
}

/// Perform nearest-neighbor 2x upsampling on spatial data.
fn upsample_spatial<T: Copy + Default>(data: &[T], c: usize, h: usize, w: usize) -> Vec<T> {
    let out_h = 2 * h;
    let out_w = 2 * w;
    let mut out_data = vec![T::default(); c * out_h * out_w];

    for ch in 0..c {
        for i in 0..h {
            for j in 0..w {
                let val = data[ch * h * w + i * w + j];
                for di in 0..2 {
                    for dj in 0..2 {
                        out_data[ch * out_h * out_w + (2 * i + di) * out_w + (2 * j + dj)] = val;
                    }
                }
            }
        }
    }
    out_data
}

impl Upsample<Element> {
    pub(crate) fn prove_step<A: AsRef<Tensor<E>>, E: ExtensionField>(
        &self,
        _node_id: NodeId,
        last_claims: Vec<&Claim<E>>,
        _inputs: &[A],
        w_bits: usize,
    ) -> anyhow::Result<(Vec<Claim<E>>, UpsampleProof)> {
        ensure!(last_claims.len() == 1, "Upsample expects 1 output claim");
        let last_claim = last_claims[0];
        ensure!(
            last_claim.point.len() >= 2,
            "Upsample: claim point must have at least 2 variables"
        );

        // Remove the 2 replication bits from the point.
        let input_point = remove_replication_bits(&last_claim.point, w_bits);

        Ok((
            vec![Claim::new(input_point, last_claim.eval)],
            UpsampleProof,
        ))
    }
}

impl Evaluate<f32> for Upsample<f32> {
    fn evaluate<E: ExtensionField>(
        &self,
        inputs: &[&Tensor<f32>],
        _unpadded_input_shapes: Vec<Shape>,
    ) -> anyhow::Result<LayerOut<f32, E>> {
        ensure!(inputs.len() == 1, "Upsample expects 1 input");
        let shape = inputs[0].get_shape();
        let (c, h, w) = extract_chw(&shape)?;
        let out_data = upsample_spatial(inputs[0].get_data(), c, h, w);
        let out_shape = upsample_output_shape(&shape);
        let result = Tensor::new(out_shape, out_data);
        Ok(LayerOut::from_vec(vec![result]))
    }
}

impl Evaluate<Element> for Upsample<Element> {
    fn evaluate<E: ExtensionField>(
        &self,
        inputs: &[&Tensor<Element>],
        _unpadded_input_shapes: Vec<Shape>,
    ) -> anyhow::Result<LayerOut<Element, E>> {
        ensure!(inputs.len() == 1, "Upsample expects 1 input");
        let shape = inputs[0].get_shape();
        let (c, h, w) = extract_chw(&shape)?;

        // Proper spatial nearest-neighbor 2x upsample
        let out_data = upsample_spatial(inputs[0].get_data(), c, h, w);
        let out_shape = Shape::from(vec![c, 2 * h, 2 * w]);
        let result = Tensor::new(out_shape, out_data);
        Ok(LayerOut::from_vec(vec![result]))
    }
}

impl<N: Number> OpInfo for Upsample<N> {
    fn output_shapes(&self, input_shapes: &[Shape], padding_mode: PaddingMode) -> Vec<Shape> {
        assert!(
            input_shapes.len() == 1,
            "Upsample expects 1 input shape, got {}",
            input_shapes.len()
        );

        match padding_mode {
            PaddingMode::NoPadding => vec![upsample_output_shape(&input_shapes[0])],
            PaddingMode::Padding => vec![upsample_padded_shape(&input_shapes[0])],
        }
    }

    fn num_outputs(&self, _num_inputs: usize) -> usize {
        1
    }

    fn describe(&self) -> String {
        "Upsample".to_string()
    }

    fn is_provable(&self) -> bool {
        true
    }
}

impl OpInfo for UpsampleCtx {
    fn output_shapes(&self, input_shapes: &[Shape], padding_mode: PaddingMode) -> Vec<Shape> {
        match padding_mode {
            PaddingMode::NoPadding => vec![upsample_output_shape(&input_shapes[0])],
            PaddingMode::Padding => vec![upsample_padded_shape(&input_shapes[0])],
        }
    }

    fn num_outputs(&self, _num_inputs: usize) -> usize {
        1
    }

    fn describe(&self) -> String {
        "Upsample".to_string()
    }

    fn is_provable(&self) -> bool {
        true
    }
}

impl<E> ProveInfo<E> for Upsample<Element>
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
        // w_bits will be set during padding when we know the padded shapes.
        // Default to 0; will be overridden by the prove/verify which uses ShapeStep.
        let ctx = UpsampleCtx { node_id: id, w_bits: 0 };
        Ok((LayerCtx::Upsample(ctx), aux))
    }
}

impl PadOp for Upsample<Element> {
    fn pad_node(self, si: &mut ShapeInfo) -> anyhow::Result<Self>
    where
        Self: Sized,
    {
        ensure!(
            si.shapes.len() == 1,
            "Upsample expects 1 input shape, got {}",
            si.shapes.len()
        );

        let unpadded_input_shapes = si.unpadded_input_shapes();
        let padded_input_shapes = si.padded_input_shapes();

        let unpadded_output =
            self.output_shapes(&unpadded_input_shapes, PaddingMode::NoPadding);
        let padded_output =
            self.output_shapes(&padded_input_shapes, PaddingMode::Padding);

        ensure!(
            unpadded_output.len() == 1 && padded_output.len() == 1,
            "Upsample must produce exactly 1 output"
        );

        si.shapes = vec![ShapeData {
            input_shape_padded: padded_output[0].clone(),
            ignore_garbage_pad: None,
            input_shape_og: unpadded_output[0].clone(),
        }];

        Ok(self)
    }
}

impl QuantizeOp for Upsample<f32> {
    type QuantizedOp = Upsample<Element>;

    fn quantize_op<S: ScalingStrategy>(
        self,
        _data: &S::AuxData,
        _node_id: NodeId,
        input_scaling: &[ScalingFactor],
    ) -> anyhow::Result<QuantizeOutput<Self::QuantizedOp>> {
        let output_scaling = input_scaling[0];
        Ok(QuantizeOutput::new(
            Upsample::<Element>::new(),
            vec![output_scaling],
        ))
    }
}

impl<E, PCS> ProvableOp<E, PCS> for Upsample<Element>
where
    E: ExtensionField,
    E::BaseField: Serialize + DeserializeOwned,
    E: Serialize + DeserializeOwned,
    PCS: PolynomialCommitmentScheme<E>,
{
    type Ctx = UpsampleCtx;

    fn prove<T>(
        &self,
        node_id: NodeId,
        ctx: &Self::Ctx,
        last_claims: Vec<&Claim<E>>,
        step_data: &StepData<E, E>,
        prover: &mut Prover<E, T, PCS>,
    ) -> anyhow::Result<Vec<Claim<E>>>
    where
        T: Transcript<E>,
    {
        // Get w_bits from the padded output tensor shape
        let padded_output_shape = step_data.outputs.outputs()[0].get_shape();
        let (_, _, w_out) = extract_chw(&padded_output_shape)?;
        let w_bits = w_out.trailing_zeros() as usize;

        let (output_claims, proof) =
            self.prove_step(node_id, last_claims, &step_data.inputs, w_bits)?;

        prover.push_proof(node_id, LayerProof::Upsample(proof));
        Ok(output_claims)
    }
}

impl<E, PCS> VerifiableCtx<E, PCS> for UpsampleCtx
where
    E: ExtensionField,
    E::BaseField: Serialize + DeserializeOwned,
    E: Serialize + DeserializeOwned,
    PCS: PolynomialCommitmentScheme<E>,
{
    type Proof = UpsampleProof;

    fn verify<T: Transcript<E>>(
        &self,
        _proof: &Self::Proof,
        last_claims: &[&Claim<E>],
        _verifier: &mut Verifier<E, T, PCS>,
        shape_step: &ShapeStep,
    ) -> anyhow::Result<Vec<Claim<E>>> {
        ensure!(last_claims.len() == 1, "Upsample expects 1 output claim");
        let last_claim = last_claims[0];

        ensure!(
            last_claim.point.len() >= 2,
            "Upsample: claim point must have at least 2 variables"
        );

        // Get w_bits from the padded output shape
        let padded_output_shape = &shape_step.padded_output_shape[0];
        let (_, _, w_out) = extract_chw(padded_output_shape)?;
        let w_bits = w_out.trailing_zeros() as usize;

        let input_point = remove_replication_bits(&last_claim.point, w_bits);

        Ok(vec![Claim::new(input_point, last_claim.eval)])
    }
}

#[cfg(test)]
mod test {
    use crate::{
        Element,
        layers::Layer,
        model::{Model, test::prove_model},
    };

    use super::*;

    #[test]
    fn test_upsample_proving() {
        // [2, 4, 4] → [2, 8, 8]
        let input_shape = Shape::from(vec![2, 4, 4]);

        for _ in 0..10 {
            let mut model = Model::new_from_input_shapes(
                vec![input_shape.clone()],
                PaddingMode::NoPadding,
            );
            let upsample = Upsample::new();
            let _ = model
                .add_consecutive_layer(Layer::Upsample(upsample), None)
                .unwrap();
            model.route_output(None).unwrap();
            model.describe();
            prove_model(model).unwrap();
        }
    }

    #[test]
    fn test_upsample_small() {
        // Smallest case: [1, 2, 2] → [1, 4, 4]
        let input_shape = Shape::from(vec![1, 2, 2]);

        for _ in 0..10 {
            let mut model = Model::new_from_input_shapes(
                vec![input_shape.clone()],
                PaddingMode::NoPadding,
            );
            let upsample = Upsample::new();
            let _ = model
                .add_consecutive_layer(Layer::Upsample(upsample), None)
                .unwrap();
            model.route_output(None).unwrap();
            model.describe();
            prove_model(model).unwrap();
        }
    }

    #[test]
    fn test_upsample_non_power_of_2() {
        // Non-power-of-2 dimensions: [3, 5, 7] → [3, 10, 14]
        let input_shape = Shape::from(vec![3, 5, 7]);

        for _ in 0..10 {
            let mut model = Model::new_from_input_shapes(
                vec![input_shape.clone()],
                PaddingMode::NoPadding,
            );
            let upsample = Upsample::new();
            let _ = model
                .add_consecutive_layer(Layer::Upsample(upsample), None)
                .unwrap();
            model.route_output(None).unwrap();
            model.describe();
            prove_model(model).unwrap();
        }
    }
}
