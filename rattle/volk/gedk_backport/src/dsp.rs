/// Interleaved IEEE-754 single-precision complex sample matching VOLK's `lv_32fc_t`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complexf {
    pub re: f32,
    pub im: f32,
}

impl Complexf {
    #[inline(always)]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_32fc_32f_avx2(input: &[Complexf], taps: &[f32]) -> Complexf {
    let n = input.len().min(taps.len());
    let mut re = 0.0_f32;
    let mut im = 0.0_f32;
    let mut i = 0usize;
    while i + 8 <= n {
        let mut pr = [0.0f32; 8];
        let mut pi = [0.0f32; 8];
        for lane in 0..8 {
            let a = input[i + lane];
            let t = taps[i + lane];
            pr[lane] = a.re * t;
            pi[lane] = a.im * t;
        }
        for lane in 0..8 {
            re += pr[lane];
            im += pi[lane];
        }
        i += 8;
    }
    while i < n {
        let a = input[i];
        let t = taps[i];
        re += a.re * t;
        im += a.im * t;
        i += 1;
    }
    Complexf::new(re, im)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_32fc_x2_avx2_fma(input: &[Complexf], taps: &[Complexf]) -> Complexf {
    let n = input.len().min(taps.len());
    let pairs = n / 2;
    let mut sum0_re = 0.0_f32;
    let mut sum0_im = 0.0_f32;
    let mut sum1_re = 0.0_f32;
    let mut sum1_im = 0.0_f32;
    for p in 0..pairs {
        let i = p * 2;
        let a0 = input[i];
        let b0 = taps[i];
        let a1 = input[i + 1];
        let b1 = taps[i + 1];
        sum0_re += a0.re.mul_add(b0.re, -(a0.im * b0.im));
        sum0_im += a0.im.mul_add(b0.re, a0.re * b0.im);
        sum1_re += a1.re.mul_add(b1.re, -(a1.im * b1.im));
        sum1_im += a1.im.mul_add(b1.re, a1.re * b1.im);
    }
    let mut res_re = sum0_re + sum1_re;
    let mut res_im = sum0_im + sum1_im;
    if (n & 1) != 0 {
        let a = input[n - 1];
        let b = taps[n - 1];
        res_re += a.re.mul_add(b.re, -(a.im * b.im));
        res_im += a.im.mul_add(b.re, a.re * b.im);
    }
    Complexf::new(res_re, res_im)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn conj_dot_32fc_x2_avx2_fma(input: &[Complexf], taps: &[Complexf]) -> Complexf {
    let n = input.len().min(taps.len());
    let mut re = 0.0_f32;
    let mut im = 0.0_f32;
    for i in 0..n {
        let a = input[i];
        let b = taps[i];
        let bi_neg = -b.im;
        re += a.re.mul_add(b.re, -(a.im * bi_neg));
        im += a.im.mul_add(b.re, a.re * bi_neg);
    }
    Complexf::new(re, im)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mul_32fc_x2_avx2_fma(a: &[Complexf], b: &[Complexf], out: &mut [Complexf]) -> usize {
    let n = a.len().min(b.len()).min(out.len());
    for ((av, bv), dst) in a[..n].iter().zip(&b[..n]).zip(&mut out[..n]) {
        *dst = Complexf::new(
            av.re.mul_add(bv.re, -(av.im * bv.im)),
            av.re.mul_add(bv.im, av.im * bv.re),
        );
    }
    n
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mag_32fc_avx2_fma(input: &[Complexf], out: &mut [f32]) -> usize {
    let n = input.len().min(out.len());
    for (v, dst) in input[..n].iter().zip(&mut out[..n]) {
        *dst = v.re.mul_add(v.re, v.im * v.im).sqrt();
    }
    n
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn magsq_32fc_avx2_fma(input: &[Complexf], out: &mut [f32]) -> usize {
    let n = input.len().min(out.len());
    for (v, dst) in input[..n].iter().zip(&mut out[..n]) {
        *dst = v.re.mul_add(v.re, v.im * v.im);
    }
    n
}

/// Port of `volk_32fc_32f_dot_prod_32fc_generic`.
pub fn volk_32fc_32f_dot_prod_32fc(input: &[Complexf], taps: &[f32]) -> Complexf {
    #[cfg(feature = "rattle")]
    match crate::rattle_bridge::Mode::active() {
        crate::rattle_bridge::Mode::Opt => {
            return crate::rattle_bridge::dot_32fc_32f(input, taps, true);
        }
        crate::rattle_bridge::Mode::Base => {
            return crate::rattle_bridge::dot_32fc_32f(input, taps, false);
        }
        crate::rattle_bridge::Mode::Rust => {}
    }

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return unsafe { dot_32fc_32f_avx2(input, taps) };
    }

    let n = input.len().min(taps.len());
    let mut re = 0.0_f32;
    let mut im = 0.0_f32;
    for i in 0..n {
        let a = input[i];
        let t = taps[i];
        re += a.re * t;
        im += a.im * t;
    }
    Complexf::new(re, im)
}

pub fn volk_32fc_32f_dot_prod_32fc_batch(
    input: &[Complexf],
    taps: &[f32],
    out: &mut [Complexf],
    blocks: usize,
    blk_len: usize,
) {
    #[cfg(feature = "rattle")]
    if crate::rattle_bridge::Mode::active() == crate::rattle_bridge::Mode::Opt {
        crate::rattle_bridge::dot_32fc_32f_batch(input, taps, out, blocks, blk_len);
        return;
    }
    for (k, dst) in out.iter_mut().take(blocks).enumerate() {
        let s = k * blk_len;
        *dst = volk_32fc_32f_dot_prod_32fc(&input[s..s + blk_len], &taps[s..s + blk_len]);
    }
}

/// Port of `volk_32fc_x2_dot_prod_32fc_generic`.
pub fn volk_32fc_x2_dot_prod_32fc(input: &[Complexf], taps: &[Complexf]) -> Complexf {
    #[cfg(feature = "rattle")]
    match crate::rattle_bridge::Mode::active() {
        crate::rattle_bridge::Mode::Opt => {
            return crate::rattle_bridge::dot_32fc_x2(input, taps, true);
        }
        crate::rattle_bridge::Mode::Base => {
            return crate::rattle_bridge::dot_32fc_x2(input, taps, false);
        }
        crate::rattle_bridge::Mode::Rust => {}
    }

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return unsafe { dot_32fc_x2_avx2_fma(input, taps) };
    }

    let n = input.len().min(taps.len());
    let pairs = n / 2;
    let mut sum0_re = 0.0_f32;
    let mut sum0_im = 0.0_f32;
    let mut sum1_re = 0.0_f32;
    let mut sum1_im = 0.0_f32;
    for p in 0..pairs {
        let i = p * 2;
        let a0 = input[i];
        let b0 = taps[i];
        let a1 = input[i + 1];
        let b1 = taps[i + 1];
        sum0_re += a0.re.mul_add(b0.re, -(a0.im * b0.im));
        sum0_im += a0.im.mul_add(b0.re, a0.re * b0.im);
        sum1_re += a1.re.mul_add(b1.re, -(a1.im * b1.im));
        sum1_im += a1.im.mul_add(b1.re, a1.re * b1.im);
    }
    let mut res_re = sum0_re + sum1_re;
    let mut res_im = sum0_im + sum1_im;
    if (n & 1) != 0 {
        let a = input[n - 1];
        let b = taps[n - 1];
        res_re += a.re.mul_add(b.re, -(a.im * b.im));
        res_im += a.im.mul_add(b.re, a.re * b.im);
    }
    Complexf::new(res_re, res_im)
}

pub fn volk_32fc_x2_dot_prod_32fc_batch(
    input: &[Complexf],
    taps: &[Complexf],
    out: &mut [Complexf],
    blocks: usize,
    blk_len: usize,
) {
    #[cfg(feature = "rattle")]
    if crate::rattle_bridge::Mode::active() == crate::rattle_bridge::Mode::Opt {
        crate::rattle_bridge::dot_32fc_x2_batch(input, taps, out, blocks, blk_len);
        return;
    }
    for (k, dst) in out.iter_mut().take(blocks).enumerate() {
        let s = k * blk_len;
        *dst = volk_32fc_x2_dot_prod_32fc(&input[s..s + blk_len], &taps[s..s + blk_len]);
    }
}

/// Port of `volk_32fc_x2_conjugate_dot_prod_32fc_generic`.
pub fn volk_32fc_x2_conjugate_dot_prod_32fc(input: &[Complexf], taps: &[Complexf]) -> Complexf {
    #[cfg(feature = "rattle")]
    match crate::rattle_bridge::Mode::active() {
        crate::rattle_bridge::Mode::Opt => {
            return crate::rattle_bridge::conj_dot_32fc_x2(input, taps, true);
        }
        crate::rattle_bridge::Mode::Base => {
            return crate::rattle_bridge::conj_dot_32fc_x2(input, taps, false);
        }
        crate::rattle_bridge::Mode::Rust => {}
    }

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return unsafe { conj_dot_32fc_x2_avx2_fma(input, taps) };
    }

    let n = input.len().min(taps.len());
    let mut re = 0.0_f32;
    let mut im = 0.0_f32;
    for i in 0..n {
        let a = input[i];
        let b = taps[i];
        let bi_neg = -b.im;
        re += a.re.mul_add(b.re, -(a.im * bi_neg));
        im += a.im.mul_add(b.re, a.re * bi_neg);
    }
    Complexf::new(re, im)
}

pub fn volk_32fc_x2_conjugate_dot_prod_32fc_batch(
    input: &[Complexf],
    taps: &[Complexf],
    out: &mut [Complexf],
    blocks: usize,
    blk_len: usize,
) {
    #[cfg(feature = "rattle")]
    if crate::rattle_bridge::Mode::active() == crate::rattle_bridge::Mode::Opt {
        crate::rattle_bridge::conj_dot_32fc_x2_batch(input, taps, out, blocks, blk_len);
        return;
    }
    for (k, dst) in out.iter_mut().take(blocks).enumerate() {
        let s = k * blk_len;
        *dst = volk_32fc_x2_conjugate_dot_prod_32fc(&input[s..s + blk_len], &taps[s..s + blk_len]);
    }
}

/// Port of `volk_32fc_x2_multiply_32fc_generic`.
pub fn volk_32fc_x2_multiply_32fc(a: &[Complexf], b: &[Complexf], out: &mut [Complexf]) -> usize {
    #[cfg(feature = "rattle")]
    match crate::rattle_bridge::Mode::active() {
        crate::rattle_bridge::Mode::Opt => {
            return crate::rattle_bridge::mul_32fc_x2(a, b, out, true);
        }
        crate::rattle_bridge::Mode::Base => {
            return crate::rattle_bridge::mul_32fc_x2(a, b, out, false);
        }
        crate::rattle_bridge::Mode::Rust => {}
    }

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return unsafe { mul_32fc_x2_avx2_fma(a, b, out) };
    }

    let n = a.len().min(b.len()).min(out.len());
    for i in 0..n {
        let av = a[i];
        let bv = b[i];
        out[i] = Complexf::new(
            av.re.mul_add(bv.re, -(av.im * bv.im)),
            av.re.mul_add(bv.im, av.im * bv.re),
        );
    }
    n
}

/// Port of `volk_32fc_magnitude_32f_generic`.
pub fn volk_32fc_magnitude_32f(input: &[Complexf], out: &mut [f32]) -> usize {
    #[cfg(feature = "rattle")]
    match crate::rattle_bridge::Mode::active() {
        crate::rattle_bridge::Mode::Opt => {
            return crate::rattle_bridge::mag_32fc(input, out, true);
        }
        crate::rattle_bridge::Mode::Base => {
            return crate::rattle_bridge::mag_32fc(input, out, false);
        }
        crate::rattle_bridge::Mode::Rust => {}
    }

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return unsafe { mag_32fc_avx2_fma(input, out) };
    }

    let n = input.len().min(out.len());
    for i in 0..n {
        let v = input[i];
        out[i] = v.re.mul_add(v.re, v.im * v.im).sqrt();
    }
    n
}

/// Port of `volk_32fc_magnitude_squared_32f_generic`.
pub fn volk_32fc_magnitude_squared_32f(input: &[Complexf], out: &mut [f32]) -> usize {
    #[cfg(feature = "rattle")]
    match crate::rattle_bridge::Mode::active() {
        crate::rattle_bridge::Mode::Opt => {
            return crate::rattle_bridge::magsq_32fc(input, out, true);
        }
        crate::rattle_bridge::Mode::Base => {
            return crate::rattle_bridge::magsq_32fc(input, out, false);
        }
        crate::rattle_bridge::Mode::Rust => {}
    }

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return unsafe { magsq_32fc_avx2_fma(input, out) };
    }

    let n = input.len().min(out.len());
    for i in 0..n {
        let v = input[i];
        out[i] = v.re.mul_add(v.re, v.im * v.im);
    }
    n
}
