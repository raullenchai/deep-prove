//! Fan-out claim reduction for GKR protocol.
//!
//! When a node's output is consumed by multiple downstream nodes (fan-out),
//! each consumer generates a separate claim about the output polynomial.
//! This module reduces two claims to a single claim using univariate
//! polynomial interpolation (standard GKR technique).
//!
//! Given claims (r₁, v₁) and (r₂, v₂) about polynomial f:
//! 1. Define l(t) = (1-t)·r₁ + t·r₂
//! 2. Define g(t) = f(l(t)), a univariate polynomial of degree ≤ n_vars
//! 3. g(0) = v₁, g(1) = v₂ (known to verifier)
//! 4. Prover sends g(2), g(3), ..., g(n_vars)
//! 5. Verifier draws random τ
//! 6. Reduced claim: f(l(τ)) = g(τ) at point r* = l(τ)

use crate::Claim;
use ff_ext::ExtensionField;
use multilinear_extensions::mle::{IntoMLE, MultilinearExtension};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use transcript::Transcript;

/// Proof for reducing two claims about the same polynomial to a single claim.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FanoutReductionProof<E> {
    /// Evaluations g(2), g(3), ..., g(n_vars) where g(t) = f(l(t)).
    /// g(0) = v₁ and g(1) = v₂ are known from the input claims.
    pub extra_evals: Vec<E>,
}

/// Prover: reduce two claims about the same polynomial to one.
///
/// `poly_evals` is the polynomial's evaluations on the boolean hypercube
/// (i.e., the output tensor data).
pub fn reduce_two_claims_prover<E: ExtensionField, T: Transcript<E>>(
    claim1: &Claim<E>,
    claim2: &Claim<E>,
    poly_evals: &[E],
    transcript: &mut T,
) -> (Claim<E>, FanoutReductionProof<E>) {
    let n_vars = claim1.mle_num_vars();
    assert_eq!(claim2.mle_num_vars(), n_vars);

    let r1 = &claim1.point;
    let r2 = &claim2.point;

    // Build MLE from evaluation data
    let mle = poly_evals.to_vec().into_mle();

    // Evaluate g(t) = f(l(t)) for t = 0, 1, 2, ..., n_vars
    // g(0) = claim1.eval, g(1) = claim2.eval
    let mut g_evals = Vec::with_capacity(n_vars + 1);
    g_evals.push(claim1.eval);
    g_evals.push(claim2.eval);

    for t in 2..=n_vars {
        let t_e = E::from_canonical_u64(t as u64);
        // l(t) = r1 + t * (r2 - r1)
        let point: Vec<E> = r1.iter().zip(r2.iter())
            .map(|(&a, &b)| a + t_e * (b - a))
            .collect();
        g_evals.push(mle.evaluate(&point));
    }

    // Append extra evaluations to transcript for Fiat-Shamir
    let extra_evals: Vec<E> = g_evals[2..].to_vec();
    transcript.append_field_element_exts(&extra_evals);

    // Draw random challenge τ
    let tau = transcript
        .get_and_append_challenge(b"fanout_reduce")
        .elements;

    // Compute reduced point: l(τ) = r1 + τ * (r2 - r1)
    let r_star: Vec<E> = r1
        .iter()
        .zip(r2.iter())
        .map(|(&a, &b)| a + tau * (b - a))
        .collect();

    // Compute g(τ) using Lagrange interpolation
    let v_star = lagrange_eval(&g_evals, tau);

    let reduced_claim = Claim::new(r_star, v_star);
    let proof = FanoutReductionProof { extra_evals };

    (reduced_claim, proof)
}

/// Verifier: verify fan-out reduction and return the reduced claim.
pub fn reduce_two_claims_verifier<E, T>(
    claim1: &Claim<E>,
    claim2: &Claim<E>,
    proof: &FanoutReductionProof<E>,
    transcript: &mut T,
) -> anyhow::Result<Claim<E>>
where
    E: ExtensionField + Serialize + DeserializeOwned,
    E::BaseField: Serialize + DeserializeOwned,
    T: Transcript<E>,
{
    let n_vars = claim1.mle_num_vars();
    anyhow::ensure!(
        claim2.mle_num_vars() == n_vars,
        "claim point lengths must match"
    );
    anyhow::ensure!(
        proof.extra_evals.len() == n_vars - 1,
        "expected {} extra evaluations, got {}",
        n_vars - 1,
        proof.extra_evals.len()
    );

    let r1 = &claim1.point;
    let r2 = &claim2.point;

    // Reconstruct g evaluations: g(0) = v1, g(1) = v2, g(2..n_vars) from proof
    let mut g_evals = Vec::with_capacity(n_vars + 1);
    g_evals.push(claim1.eval);
    g_evals.push(claim2.eval);
    g_evals.extend_from_slice(&proof.extra_evals);

    // Append extra evaluations to transcript (same as prover)
    transcript.append_field_element_exts(&proof.extra_evals);

    // Draw same random challenge τ
    let tau = transcript
        .get_and_append_challenge(b"fanout_reduce")
        .elements;

    // Compute reduced point: l(τ)
    let r_star: Vec<E> = r1
        .iter()
        .zip(r2.iter())
        .map(|(&a, &b)| a + tau * (b - a))
        .collect();

    // Evaluate g(τ) using Lagrange interpolation
    let v_star = lagrange_eval(&g_evals, tau);

    Ok(Claim::new(r_star, v_star))
}

/// Lagrange interpolation: evaluate polynomial through
/// (0, g[0]), (1, g[1]), ..., (n-1, g[n-1]) at point t.
fn lagrange_eval<E: ExtensionField>(g_evals: &[E], t: E) -> E {
    let n = g_evals.len();
    let mut result = E::ZERO;
    for i in 0..n {
        let mut basis = E::ONE;
        let i_e = E::from_canonical_u64(i as u64);
        for j in 0..n {
            if j != i {
                let j_e = E::from_canonical_u64(j as u64);
                // basis *= (t - j) / (i - j)
                basis *= (t - j_e) * (i_e - j_e).inverse();
            }
        }
        result += g_evals[i] * basis;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use ff_ext::GoldilocksExt2;
    use p3_field::FieldAlgebra;

    type E = GoldilocksExt2;

    #[test]
    fn test_lagrange_interpolation() {
        // Test with a simple polynomial: f(x) = 2x + 1
        // f(0) = 1, f(1) = 3, f(2) = 5
        let evals = vec![E::from_canonical_u64(1u64), E::from_canonical_u64(3u64), E::from_canonical_u64(5u64)];
        // f(3) should be 7
        let result = lagrange_eval(&evals, E::from_canonical_u64(3u64));
        assert_eq!(result, E::from_canonical_u64(7u64));
    }

    #[test]
    fn test_reduce_two_claims() {
        // Create a simple 2-variable MLE: f(x0, x1) = 1 + 2*x0 + 3*x1 + 4*x0*x1
        // Evaluations on boolean hypercube: f(0,0)=1, f(1,0)=3, f(0,1)=4, f(1,1)=10
        let poly_evals: Vec<E> = vec![
            E::from_canonical_u64(1u64),
            E::from_canonical_u64(3u64),
            E::from_canonical_u64(4u64),
            E::from_canonical_u64(10u64),
        ];
        let mle = poly_evals.clone().into_mle();

        // Create two claims at different points
        let r1 = vec![E::from_canonical_u64(2u64), E::from_canonical_u64(3u64)];
        let v1 = mle.evaluate(&r1);
        let claim1 = Claim::new(r1, v1);

        let r2 = vec![E::from_canonical_u64(5u64), E::from_canonical_u64(7u64)];
        let v2 = mle.evaluate(&r2);
        let claim2 = Claim::new(r2, v2);

        // Prover side
        let mut prover_transcript = crate::default_transcript();
        let (reduced_claim, proof) =
            reduce_two_claims_prover(&claim1, &claim2, &poly_evals, &mut prover_transcript);

        // Verify that the reduced claim is correct
        let v_check = mle.evaluate(&reduced_claim.point);
        assert_eq!(reduced_claim.eval, v_check);

        // Verifier side
        let mut verifier_transcript = crate::default_transcript();
        let verifier_claim =
            reduce_two_claims_verifier(&claim1, &claim2, &proof, &mut verifier_transcript)
                .expect("verification failed");

        assert_eq!(verifier_claim.point, reduced_claim.point);
        assert_eq!(verifier_claim.eval, reduced_claim.eval);
    }
}
