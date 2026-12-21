use std::fs;
use std::path::PathBuf;
use volk_gedk::ui::VolkDashboard;
use volk_gedk::{
    volk_32fc_32f_dot_prod_32fc, volk_32fc_magnitude_32f, volk_32fc_magnitude_squared_32f,
    volk_32fc_x2_conjugate_dot_prod_32fc, volk_32fc_x2_dot_prod_32fc, volk_32fc_x2_multiply_32fc,
    Complexf,
};

const N: usize = 16_384;
const BLOCKS: usize = 256;
const BLK_LEN: usize = 64;
// manifest.json records max_abs_gen_vs_avx512 = 2.384e-6 (4-sig-fig rounded).
const MAX_ABS_GEN_VS_AVX512: f64 = 2.3845e-6;

fn oracle_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(rel)
}

fn read_f32(rel: &str) -> Vec<f32> {
    let bytes = fs::read(oracle_path(rel)).expect("read oracle fixture");
    assert_eq!(
        bytes.len() % 4,
        0,
        "fixture {rel} length not divisible by 4"
    );
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_cpx(rel: &str) -> Vec<Complexf> {
    let floats = read_f32(rel);
    assert_eq!(floats.len() % 2, 0, "complex fixture {rel} length not even");
    floats
        .chunks_exact(2)
        .map(|c| Complexf::new(c[0], c[1]))
        .collect()
}

fn flatten_cpx(xs: &[Complexf]) -> Vec<f32> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &c in xs {
        out.push(c.re);
        out.push(c.im);
    }
    out
}

fn to_lex_u32(x: f32) -> u32 {
    let bits = x.to_bits();
    if bits & 0x8000_0000 != 0 {
        0x8000_0000_u32.wrapping_sub(bits & 0x7FFF_FFFF)
    } else {
        0x8000_0000_u32 + bits
    }
}

struct ParityStats {
    count: usize,
    non_finite: usize,
    bit_mismatches: usize,
    max_abs_err: f64,
    max_ulp_err: u32,
}

fn compare_f32(name: &str, got: &[f32], want: &[f32]) -> ParityStats {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let mut non_finite = 0usize;
    let mut bit_mismatches = 0usize;
    let mut max_abs_err = 0.0_f64;
    let mut max_ulp_err = 0_u32;

    for (&g, &w) in got.iter().zip(want.iter()) {
        if !g.is_finite() || !w.is_finite() {
            non_finite += 1;
            continue;
        }
        if g.to_bits() != w.to_bits() {
            bit_mismatches += 1;
        }
        let abs_err = (g as f64 - w as f64).abs();
        if abs_err > max_abs_err {
            max_abs_err = abs_err;
        }
        let ulp = to_lex_u32(g).abs_diff(to_lex_u32(w));
        if ulp > max_ulp_err {
            max_ulp_err = ulp;
        }
    }

    println!(
        "PARITY {name}: len={} non_finite={} bit_mismatches={} max_abs_err={:.3e} max_ulp_err={}",
        got.len(),
        non_finite,
        bit_mismatches,
        max_abs_err,
        max_ulp_err
    );
    ParityStats {
        count: got.len(),
        non_finite,
        bit_mismatches,
        max_abs_err,
        max_ulp_err,
    }
}

fn assert_exact_0ulp(stats: &ParityStats, expected_len: usize, name: &str) {
    assert_eq!(stats.count, expected_len, "{name}: count mismatch");
    assert_eq!(stats.non_finite, 0, "{name}: non-finite values detected");
    assert_eq!(
        stats.max_ulp_err, 0,
        "{name}: expected 0 ULP, got {}",
        stats.max_ulp_err
    );
    assert_eq!(
        stats.bit_mismatches, 0,
        "{name}: expected 0 bit mismatches, got {}",
        stats.bit_mismatches
    );
    assert_eq!(
        stats.max_abs_err, 0.0,
        "{name}: expected 0.0 max_abs_err, got {:.3e}",
        stats.max_abs_err
    );
}

#[test]
fn parity_dot_32fc_32f_gen_and_avx512() {
    let a = read_cpx("inputs/a_16k.cpx32.bin");
    let taps = read_f32("inputs/taps_16k.f32.bin");
    let golden_gen = read_cpx("golden/dot_32fc_32f_gen.cpx32.bin");
    let golden_avx512 = read_cpx("golden/dot_32fc_32f_avx512.cpx32.bin");

    assert_eq!(a.len(), N);
    assert_eq!(taps.len(), N);
    assert_eq!(golden_gen.len(), BLOCKS);
    assert_eq!(golden_avx512.len(), BLOCKS);

    let mut out = vec![Complexf::default(); BLOCKS];
    for (k, dst) in out.iter_mut().enumerate() {
        let start = k * BLK_LEN;
        *dst =
            volk_32fc_32f_dot_prod_32fc(&a[start..start + BLK_LEN], &taps[start..start + BLK_LEN]);
    }

    let got_flat = flatten_cpx(&out);
    let gen_flat = flatten_cpx(&golden_gen);
    let avx_flat = flatten_cpx(&golden_avx512);

    let s_gen = compare_f32("dot_32fc_32f_gen", &got_flat, &gen_flat);
    assert_exact_0ulp(&s_gen, BLOCKS * 2, "dot_32fc_32f_gen");

    let s_avx = compare_f32("dot_32fc_32f_avx512", &got_flat, &avx_flat);
    assert_eq!(s_avx.count, BLOCKS * 2);
    assert_eq!(s_avx.non_finite, 0);
    assert!(
        s_avx.max_abs_err <= MAX_ABS_GEN_VS_AVX512,
        "dot_32fc_32f_avx512: max_abs_err={:.3e} > {:.3e}",
        s_avx.max_abs_err,
        MAX_ABS_GEN_VS_AVX512
    );
}

#[test]
fn parity_dot_32fc_x2_gen() {
    let a = read_cpx("inputs/a_16k.cpx32.bin");
    let b = read_cpx("inputs/b_16k.cpx32.bin");
    let golden = read_cpx("golden/dot_32fc_x2_gen.cpx32.bin");

    assert_eq!(a.len(), N);
    assert_eq!(b.len(), N);
    assert_eq!(golden.len(), BLOCKS);

    let mut out = vec![Complexf::default(); BLOCKS];
    for (k, dst) in out.iter_mut().enumerate() {
        let start = k * BLK_LEN;
        *dst = volk_32fc_x2_dot_prod_32fc(&a[start..start + BLK_LEN], &b[start..start + BLK_LEN]);
    }

    let stats = compare_f32("dot_32fc_x2_gen", &flatten_cpx(&out), &flatten_cpx(&golden));
    assert_exact_0ulp(&stats, BLOCKS * 2, "dot_32fc_x2_gen");
}

#[test]
fn parity_conj_dot_32fc_x2_gen() {
    let a = read_cpx("inputs/a_16k.cpx32.bin");
    let b = read_cpx("inputs/b_16k.cpx32.bin");
    let golden = read_cpx("golden/conj_dot_32fc_x2_gen.cpx32.bin");

    assert_eq!(a.len(), N);
    assert_eq!(b.len(), N);
    assert_eq!(golden.len(), BLOCKS);

    let mut out = vec![Complexf::default(); BLOCKS];
    for (k, dst) in out.iter_mut().enumerate() {
        let start = k * BLK_LEN;
        *dst = volk_32fc_x2_conjugate_dot_prod_32fc(
            &a[start..start + BLK_LEN],
            &b[start..start + BLK_LEN],
        );
    }

    let stats = compare_f32(
        "conj_dot_32fc_x2_gen",
        &flatten_cpx(&out),
        &flatten_cpx(&golden),
    );
    assert_exact_0ulp(&stats, BLOCKS * 2, "conj_dot_32fc_x2_gen");
}

#[test]
fn parity_mul_32fc_x2_16k() {
    let a = read_cpx("inputs/a_16k.cpx32.bin");
    let b = read_cpx("inputs/b_16k.cpx32.bin");
    let golden = read_cpx("golden/mul_32fc_x2_16k.cpx32.bin");

    assert_eq!(a.len(), N);
    assert_eq!(b.len(), N);
    assert_eq!(golden.len(), N);

    let mut out = vec![Complexf::default(); N];
    let n_out = volk_32fc_x2_multiply_32fc(&a, &b, &mut out);
    assert_eq!(n_out, N);

    let stats = compare_f32("mul_32fc_x2_16k", &flatten_cpx(&out), &flatten_cpx(&golden));
    assert_exact_0ulp(&stats, N * 2, "mul_32fc_x2_16k");
}

#[test]
fn parity_mag_32fc_16k() {
    let a = read_cpx("inputs/a_16k.cpx32.bin");
    let golden = read_f32("golden/mag_32fc_16k.f32.bin");

    assert_eq!(a.len(), N);
    assert_eq!(golden.len(), N);

    let mut out = vec![0.0_f32; N];
    let n_out = volk_32fc_magnitude_32f(&a, &mut out);
    assert_eq!(n_out, N);

    let stats = compare_f32("mag_32fc_16k", &out, &golden);
    assert_exact_0ulp(&stats, N, "mag_32fc_16k");
}

#[test]
fn parity_magsq_32fc_16k() {
    let a = read_cpx("inputs/a_16k.cpx32.bin");
    let golden = read_f32("golden/magsq_32fc_16k.f32.bin");

    assert_eq!(a.len(), N);
    assert_eq!(golden.len(), N);

    let mut out = vec![0.0_f32; N];
    let n_out = volk_32fc_magnitude_squared_32f(&a, &mut out);
    assert_eq!(n_out, N);

    let stats = compare_f32("magsq_32fc_16k", &out, &golden);
    assert_exact_0ulp(&stats, N, "magsq_32fc_16k");
}

#[test]
fn edge_cases_and_ui_default() {
    let mut out_cpx = [];
    let mut out_f32 = [];
    assert_eq!(
        volk_32fc_32f_dot_prod_32fc(&[], &[]),
        Complexf::new(0.0, 0.0)
    );
    assert_eq!(
        volk_32fc_x2_dot_prod_32fc(&[], &[]),
        Complexf::new(0.0, 0.0)
    );
    assert_eq!(
        volk_32fc_x2_conjugate_dot_prod_32fc(&[], &[]),
        Complexf::new(0.0, 0.0)
    );
    assert_eq!(volk_32fc_x2_multiply_32fc(&[], &[], &mut out_cpx), 0);
    assert_eq!(volk_32fc_magnitude_32f(&[], &mut out_f32), 0);
    assert_eq!(volk_32fc_magnitude_squared_32f(&[], &mut out_f32), 0);

    // Odd-length dot product tail handling.
    let a = [
        Complexf::new(1.0, 2.0),
        Complexf::new(3.0, -1.0),
        Complexf::new(-2.0, 4.0),
    ];
    let b = [
        Complexf::new(0.5, -1.5),
        Complexf::new(2.0, 1.0),
        Complexf::new(1.5, 0.25),
    ];
    let dp = volk_32fc_x2_dot_prod_32fc(&a, &b);
    assert!(dp.re.is_finite() && dp.im.is_finite());
    assert_eq!(dp, Complexf::new(6.5, 6.0));

    let cdp = volk_32fc_x2_conjugate_dot_prod_32fc(&a, &b);
    assert!(cdp.re.is_finite() && cdp.im.is_finite());
    assert_eq!(cdp, Complexf::new(0.5, 4.0));

    let dash = VolkDashboard::default();
    assert_eq!(dash.backend, "rust");
    assert_eq!(dash.dot_blocks, BLOCKS);
    assert_eq!(dash.dot_len, BLK_LEN);
    assert_eq!(dash.vec_len, N);
}
