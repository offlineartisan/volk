//! Opt-in Rattle bridge with runtime selector `VOLK_RATTLE=rust|base|opt|all`.
//! Default Cargo builds omit this module and have zero Rattle/Bazel dependency.

use crate::dsp::Complexf;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Rust,
    Base,
    Opt,
}

impl Mode {
    pub fn active() -> Self {
        static MODE: OnceLock<Mode> = OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("VOLK_RATTLE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("opt") | Ok("all") => Self::Opt,
            Ok("base") => Self::Base,
            Ok("rust") => Self::Rust,
            Ok(other) => panic!("VOLK_RATTLE must be rust, base, opt, or all (got {other:?})"),
            Err(e) => panic!("invalid VOLK_RATTLE env var: {e}"),
        })
    }
}

#[inline(always)]
fn cpx_as_f32(xs: &[Complexf]) -> &[f32] {
    // SAFETY: `Complexf` is `#[repr(C)] { re: f32, im: f32 }` with alignment 4 and size 8.
    unsafe { std::slice::from_raw_parts(xs.as_ptr() as *const f32, xs.len() * 2) }
}

#[inline(always)]
fn cpx_as_f32_mut(xs: &mut [Complexf]) -> &mut [f32] {
    // SAFETY: `Complexf` is `#[repr(C)] { re: f32, im: f32 }` with alignment 4 and size 8.
    unsafe { std::slice::from_raw_parts_mut(xs.as_mut_ptr() as *mut f32, xs.len() * 2) }
}

extern "C" {
    fn volk_rattle_dot_32fc_32f_base(
        inp_ptr: *const f32,
        inp_len: usize,
        taps_ptr: *const f32,
        taps_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        n: usize,
    );
    fn volk_rattle_dot_32fc_x2_base(
        a_ptr: *const f32,
        a_len: usize,
        b_ptr: *const f32,
        b_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        n: usize,
    );
    fn volk_rattle_conj_dot_32fc_x2_base(
        a_ptr: *const f32,
        a_len: usize,
        b_ptr: *const f32,
        b_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        n: usize,
    );
    fn volk_rattle_mul_32fc_x2_base(
        a_ptr: *const f32,
        a_len: usize,
        b_ptr: *const f32,
        b_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        n: usize,
    );
    fn volk_rattle_mag_32fc_base(
        inp_ptr: *const f32,
        inp_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        n: usize,
    );
    fn volk_rattle_magsq_32fc_base(
        inp_ptr: *const f32,
        inp_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        n: usize,
    );

    fn volk_rattle_dot_32fc_32f_opt(
        inp_ptr: *const f32,
        inp_len: usize,
        taps_ptr: *const f32,
        taps_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        n: usize,
    );
    fn volk_rattle_dot_32fc_32f_batch_opt(
        inp_ptr: *const f32,
        inp_len: usize,
        taps_ptr: *const f32,
        taps_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        blocks: usize,
        blk_len: usize,
    );
    fn volk_rattle_dot_32fc_x2_opt(
        a_ptr: *const f32,
        a_len: usize,
        b_ptr: *const f32,
        b_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        n: usize,
    );
    fn volk_rattle_dot_32fc_x2_batch_opt(
        a_ptr: *const f32,
        a_len: usize,
        b_ptr: *const f32,
        b_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        blocks: usize,
        blk_len: usize,
    );
    fn volk_rattle_conj_dot_32fc_x2_opt(
        a_ptr: *const f32,
        a_len: usize,
        b_ptr: *const f32,
        b_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        n: usize,
    );
    fn volk_rattle_conj_dot_32fc_x2_batch_opt(
        a_ptr: *const f32,
        a_len: usize,
        b_ptr: *const f32,
        b_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        blocks: usize,
        blk_len: usize,
    );
    fn volk_rattle_mul_32fc_x2_opt(
        a_ptr: *const f32,
        a_len: usize,
        b_ptr: *const f32,
        b_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        n: usize,
    );
    fn volk_rattle_mag_32fc_opt(
        inp_ptr: *const f32,
        inp_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        n: usize,
    );
    fn volk_rattle_magsq_32fc_opt(
        inp_ptr: *const f32,
        inp_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        n: usize,
    );
}

pub fn dot_32fc_32f(input: &[Complexf], taps: &[f32], opt: bool) -> Complexf {
    let n = input.len().min(taps.len());
    let inp = cpx_as_f32(&input[..n]);
    let mut out = [0.0f32; 2];
    unsafe {
        if opt {
            volk_rattle_dot_32fc_32f_opt(
                inp.as_ptr(),
                inp.len(),
                taps.as_ptr(),
                taps.len(),
                out.as_mut_ptr(),
                out.len(),
                n,
            );
        } else {
            volk_rattle_dot_32fc_32f_base(
                inp.as_ptr(),
                inp.len(),
                taps.as_ptr(),
                taps.len(),
                out.as_mut_ptr(),
                out.len(),
                n,
            );
        }
    }
    Complexf::new(out[0], out[1])
}

pub fn dot_32fc_32f_batch(
    input: &[Complexf],
    taps: &[f32],
    out: &mut [Complexf],
    blocks: usize,
    blk_len: usize,
) {
    assert!(input.len() >= blocks * blk_len);
    assert!(taps.len() >= blocks * blk_len);
    assert!(out.len() >= blocks);
    let inp = cpx_as_f32(input);
    let out_f = cpx_as_f32_mut(out);
    unsafe {
        volk_rattle_dot_32fc_32f_batch_opt(
            inp.as_ptr(),
            inp.len(),
            taps.as_ptr(),
            taps.len(),
            out_f.as_mut_ptr(),
            out_f.len(),
            blocks,
            blk_len,
        );
    }
}

pub fn dot_32fc_x2(a: &[Complexf], b: &[Complexf], opt: bool) -> Complexf {
    let n = a.len().min(b.len());
    let af = cpx_as_f32(&a[..n]);
    let bf = cpx_as_f32(&b[..n]);
    let mut out = [0.0f32; 2];
    unsafe {
        if opt {
            volk_rattle_dot_32fc_x2_opt(
                af.as_ptr(),
                af.len(),
                bf.as_ptr(),
                bf.len(),
                out.as_mut_ptr(),
                out.len(),
                n,
            );
        } else {
            volk_rattle_dot_32fc_x2_base(
                af.as_ptr(),
                af.len(),
                bf.as_ptr(),
                bf.len(),
                out.as_mut_ptr(),
                out.len(),
                n,
            );
        }
    }
    Complexf::new(out[0], out[1])
}

pub fn dot_32fc_x2_batch(
    a: &[Complexf],
    b: &[Complexf],
    out: &mut [Complexf],
    blocks: usize,
    blk_len: usize,
) {
    assert!(a.len() >= blocks * blk_len);
    assert!(b.len() >= blocks * blk_len);
    assert!(out.len() >= blocks);
    let af = cpx_as_f32(a);
    let bf = cpx_as_f32(b);
    let out_f = cpx_as_f32_mut(out);
    unsafe {
        volk_rattle_dot_32fc_x2_batch_opt(
            af.as_ptr(),
            af.len(),
            bf.as_ptr(),
            bf.len(),
            out_f.as_mut_ptr(),
            out_f.len(),
            blocks,
            blk_len,
        );
    }
}

pub fn conj_dot_32fc_x2(a: &[Complexf], b: &[Complexf], opt: bool) -> Complexf {
    let n = a.len().min(b.len());
    let af = cpx_as_f32(&a[..n]);
    let bf = cpx_as_f32(&b[..n]);
    let mut out = [0.0f32; 2];
    unsafe {
        if opt {
            volk_rattle_conj_dot_32fc_x2_opt(
                af.as_ptr(),
                af.len(),
                bf.as_ptr(),
                bf.len(),
                out.as_mut_ptr(),
                out.len(),
                n,
            );
        } else {
            volk_rattle_conj_dot_32fc_x2_base(
                af.as_ptr(),
                af.len(),
                bf.as_ptr(),
                bf.len(),
                out.as_mut_ptr(),
                out.len(),
                n,
            );
        }
    }
    Complexf::new(out[0], out[1])
}

pub fn conj_dot_32fc_x2_batch(
    a: &[Complexf],
    b: &[Complexf],
    out: &mut [Complexf],
    blocks: usize,
    blk_len: usize,
) {
    assert!(a.len() >= blocks * blk_len);
    assert!(b.len() >= blocks * blk_len);
    assert!(out.len() >= blocks);
    let af = cpx_as_f32(a);
    let bf = cpx_as_f32(b);
    let out_f = cpx_as_f32_mut(out);
    unsafe {
        volk_rattle_conj_dot_32fc_x2_batch_opt(
            af.as_ptr(),
            af.len(),
            bf.as_ptr(),
            bf.len(),
            out_f.as_mut_ptr(),
            out_f.len(),
            blocks,
            blk_len,
        );
    }
}

pub fn mul_32fc_x2(a: &[Complexf], b: &[Complexf], out: &mut [Complexf], opt: bool) -> usize {
    let n = a.len().min(b.len()).min(out.len());
    let af = cpx_as_f32(&a[..n]);
    let bf = cpx_as_f32(&b[..n]);
    let of = cpx_as_f32_mut(&mut out[..n]);
    unsafe {
        if opt {
            volk_rattle_mul_32fc_x2_opt(
                af.as_ptr(),
                af.len(),
                bf.as_ptr(),
                bf.len(),
                of.as_mut_ptr(),
                of.len(),
                n,
            );
        } else {
            volk_rattle_mul_32fc_x2_base(
                af.as_ptr(),
                af.len(),
                bf.as_ptr(),
                bf.len(),
                of.as_mut_ptr(),
                of.len(),
                n,
            );
        }
    }
    n
}

pub fn mag_32fc(input: &[Complexf], out: &mut [f32], opt: bool) -> usize {
    let n = input.len().min(out.len());
    let inp = cpx_as_f32(&input[..n]);
    unsafe {
        if opt {
            volk_rattle_mag_32fc_opt(inp.as_ptr(), inp.len(), out.as_mut_ptr(), out.len(), n);
        } else {
            volk_rattle_mag_32fc_base(inp.as_ptr(), inp.len(), out.as_mut_ptr(), out.len(), n);
        }
    }
    n
}

pub fn magsq_32fc(input: &[Complexf], out: &mut [f32], opt: bool) -> usize {
    let n = input.len().min(out.len());
    let inp = cpx_as_f32(&input[..n]);
    unsafe {
        if opt {
            volk_rattle_magsq_32fc_opt(inp.as_ptr(), inp.len(), out.as_mut_ptr(), out.len(), n);
        } else {
            volk_rattle_magsq_32fc_base(inp.as_ptr(), inp.len(), out.as_mut_ptr(), out.len(), n);
        }
    }
    n
}
