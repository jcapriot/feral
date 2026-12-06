//! Orderings: C METIS (black box) and feral-metis.

use crate::matrix::Pattern;

/// C METIS `METIS_NodeND` with default options plus `seed` and `nseps`.
/// Returns new-to-old.
pub fn metis(p: &Pattern, seed: i32, nseps: i32) -> anyhow::Result<Vec<i32>> {
    metis_with(p, seed, nseps, true)
}

/// [`metis`] with graph compression (`METIS_OPTION_COMPRESS`, on by
/// default) switched on or off.
pub fn metis_with(p: &Pattern, seed: i32, nseps: i32, compress: bool) -> anyhow::Result<Vec<i32>> {
    use metis_sys as m;
    let mut nv = i32::try_from(p.n)?;
    let mut xadj = p.col_ptr.clone();
    let mut adjncy = p.row_idx.clone();
    if p.n <= 1 || adjncy.is_empty() {
        return Ok((0..nv).collect());
    }
    let mut opts = [0i32; m::METIS_NOPTIONS as usize];
    let mut perm = vec![0i32; p.n];
    let mut iperm = vec![0i32; p.n];
    // SAFETY: plain C call on owned buffers of the sizes METIS documents.
    let ret = unsafe {
        m::METIS_SetDefaultOptions(opts.as_mut_ptr());
        opts[m::moptions_et_METIS_OPTION_NUMBERING as usize] = 0;
        opts[m::moptions_et_METIS_OPTION_SEED as usize] = seed;
        opts[m::moptions_et_METIS_OPTION_NSEPS as usize] = nseps.max(1);
        opts[m::moptions_et_METIS_OPTION_COMPRESS as usize] = i32::from(compress);
        m::METIS_NodeND(
            &mut nv,
            xadj.as_mut_ptr(),
            adjncy.as_mut_ptr(),
            std::ptr::null_mut(),
            opts.as_mut_ptr(),
            perm.as_mut_ptr(),
            iperm.as_mut_ptr(),
        )
    };
    anyhow::ensure!(ret == m::rstatus_et_METIS_OK, "METIS_NodeND returned {ret}");
    Ok(perm)
}

/// feral-metis `metis_order_full`. Returns new-to-old.
pub fn feral(p: &Pattern, opts: &feral_metis::MetisOptions) -> anyhow::Result<Vec<i32>> {
    let pat = feral_metis::CscPattern::new(p.n, &p.col_ptr, &p.row_idx)
        .ok_or_else(|| anyhow::anyhow!("invalid pattern"))?;
    let (perm, _, _) =
        feral_metis::metis_order_full(&pat, opts).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    Ok(perm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::grid2d;

    fn is_perm(p: &[i32], n: usize) -> bool {
        let mut seen = vec![false; n];
        p.len() == n
            && p.iter()
                .all(|&v| (v as usize) < n && !std::mem::replace(&mut seen[v as usize], true))
    }

    #[test]
    fn metis_and_feral_give_permutations() {
        let g = grid2d(40);
        assert!(is_perm(&metis(&g, 1, 1).unwrap(), 1600));
        assert!(is_perm(
            &feral(&g, &feral_metis::MetisOptions::default()).unwrap(),
            1600
        ));
    }
}
