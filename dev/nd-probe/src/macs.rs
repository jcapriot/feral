//! Factor cost of an ordering, from rivrs-sparse's symbolic analysis.

use crate::matrix::Pattern;
use faer::perm::Perm;
use faer::sparse::linalg::cholesky::SymmetricOrdering;
use faer::sparse::SymbolicSparseColMat;
use rivrs_sparse::symmetric::AptpSymbolic;

/// `(entries in L, multiply-adds)` of an LDL^T factor of `p` under `perm`
/// (new-to-old), from the exact column counts of L (before any supernode
/// amalgamation, so both orderings are measured the same way). A column of L
/// with `c` entries (diagonal included) costs `r + r(r+1)/2` multiply-adds
/// with `r = c - 1`, the formula the rivrs bench harness uses per column.
pub fn l_macs(p: &Pattern, perm: &[i32]) -> anyhow::Result<(f64, f64)> {
    let (mut entries, mut macs) = (0f64, 0f64);
    for c in col_counts(p, perm)? {
        let r = c as f64 - 1.0;
        entries += c as f64;
        macs += r + r * (r + 1.0) / 2.0;
    }
    Ok((entries, macs))
}

/// Exact column counts of L (diagonal included) under `perm` (new-to-old).
pub fn col_counts(p: &Pattern, perm: &[i32]) -> anyhow::Result<Vec<usize>> {
    let n = p.n;
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::with_capacity(p.row_idx.len() + n);
    col_ptr.push(0usize);
    for j in 0..n {
        let col = &p.row_idx[p.col_ptr[j] as usize..p.col_ptr[j + 1] as usize];
        let at = col.partition_point(|&i| (i as usize) < j);
        row_idx.extend(col[..at].iter().map(|&i| i as usize));
        row_idx.push(j);
        row_idx.extend(col[at..].iter().map(|&i| i as usize));
        col_ptr.push(row_idx.len());
    }
    let a = SymbolicSparseColMat::new_checked(n, n, col_ptr, None, row_idx);
    let fwd: Vec<usize> = perm.iter().map(|&v| v as usize).collect();
    let mut inv = vec![0usize; n];
    for (new, &old) in fwd.iter().enumerate() {
        inv[old] = new;
    }
    let perm = Perm::new_checked(fwd.into_boxed_slice(), inv.into_boxed_slice(), n);
    let sym = AptpSymbolic::analyze(a.as_ref(), SymmetricOrdering::Custom(perm.as_ref()))
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    Ok(sym.col_counts().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::Pattern;

    #[test]
    fn identity_order_on_path_graph() {
        let p = Pattern::from_edges(5, (0..4).map(|i| (i, i + 1)).collect());
        let perm: Vec<i32> = (0..5).collect();
        let (entries, macs) = l_macs(&p, &perm).unwrap();
        assert_eq!(entries, 9.0);
        assert_eq!(macs, 8.0);
    }
}
