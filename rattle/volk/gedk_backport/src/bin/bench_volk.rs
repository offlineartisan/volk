use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;
use volk_gedk::{
    volk_32fc_32f_dot_prod_32fc, volk_32fc_magnitude_32f, volk_32fc_magnitude_squared_32f,
    volk_32fc_x2_conjugate_dot_prod_32fc, volk_32fc_x2_dot_prod_32fc, volk_32fc_x2_multiply_32fc,
    Complexf,
};

const BLOCKS: usize = 256;
const BLK_LEN: usize = 64;

fn oracle_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(rel)
}

fn read_f32(rel: &str) -> Vec<f32> {
    let bytes = fs::read(oracle_path(rel)).expect("read oracle fixture");
    assert_eq!(bytes.len() % 4, 0, "fixture byte len not multiple of 4");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_cpx(rel: &str) -> Vec<Complexf> {
    let floats = read_f32(rel);
    assert_eq!(floats.len() % 2, 0, "complex fixture len not even");
    floats
        .chunks_exact(2)
        .map(|c| Complexf::new(c[0], c[1]))
        .collect()
}

fn stats(samples: &[f64]) -> (f64, f64, f64) {
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let med = s[s.len() / 2];
    let p99 = s[(s.len() * 99) / 100];
    let min = s[0];
    (med, p99, min)
}

fn bench_kernel<F: FnMut()>(name: &str, n_samples: usize, warmup: usize, rounds: usize, mut f: F) {
    for _ in 0..warmup {
        f();
    }
    let mut times_us = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        f();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        times_us.push(dt);
    }
    let (med_us, p99_us, min_us) = stats(&times_us);
    let msps = (n_samples as f64) / med_us;
    println!(
        "{name:<28} n={n_samples:<6} median={med_us:>8.3} us  p99={p99_us:>8.3} us  min={min_us:>8.3} us  throughput={msps:>9.2} MS/s"
    );
}

fn main() {
    let a = read_cpx("inputs/a_16k.cpx32.bin");
    let b = read_cpx("inputs/b_16k.cpx32.bin");
    let taps = read_f32("inputs/taps_16k.f32.bin");

    let n = a.len();
    assert_eq!(n, BLOCKS * BLK_LEN);

    let mut dot_out = vec![Complexf::default(); BLOCKS];
    let mut mul_out = vec![Complexf::default(); n];
    let mut mag_out = vec![0.0_f32; n];

    let warmup = 15usize;
    let rounds = 81usize;

    println!("volk pure-Rust baseline benchmark (warmup={warmup}, rounds={rounds}, blocks={BLOCKS}x{BLK_LEN})");

    bench_kernel("dot_32fc_32f (256x64)", n, warmup, rounds, || {
        for (k, dst) in dot_out.iter_mut().enumerate() {
            let s = k * BLK_LEN;
            *dst = volk_32fc_32f_dot_prod_32fc(
                black_box(&a[s..s + BLK_LEN]),
                black_box(&taps[s..s + BLK_LEN]),
            );
        }
        black_box(&mut dot_out);
    });

    bench_kernel("dot_32fc_x2 (256x64)", n, warmup, rounds, || {
        for (k, dst) in dot_out.iter_mut().enumerate() {
            let s = k * BLK_LEN;
            *dst = volk_32fc_x2_dot_prod_32fc(
                black_box(&a[s..s + BLK_LEN]),
                black_box(&b[s..s + BLK_LEN]),
            );
        }
        black_box(&mut dot_out);
    });

    bench_kernel("conj_dot_32fc_x2 (256x64)", n, warmup, rounds, || {
        for (k, dst) in dot_out.iter_mut().enumerate() {
            let s = k * BLK_LEN;
            *dst = volk_32fc_x2_conjugate_dot_prod_32fc(
                black_box(&a[s..s + BLK_LEN]),
                black_box(&b[s..s + BLK_LEN]),
            );
        }
        black_box(&mut dot_out);
    });

    bench_kernel("mul_32fc_x2_16k", n, warmup, rounds, || {
        let written =
            volk_32fc_x2_multiply_32fc(black_box(&a), black_box(&b), black_box(&mut mul_out));
        black_box(written);
    });

    bench_kernel("mag_32fc_16k", n, warmup, rounds, || {
        let written = volk_32fc_magnitude_32f(black_box(&a), black_box(&mut mag_out));
        black_box(written);
    });

    bench_kernel("magsq_32fc_16k", n, warmup, rounds, || {
        let written = volk_32fc_magnitude_squared_32f(black_box(&a), black_box(&mut mag_out));
        black_box(written);
    });
}
