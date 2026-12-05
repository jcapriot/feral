//! Load a matrix's sparsity pattern as a full symmetric, off-diagonal graph.

use std::path::Path;

/// Full symmetric pattern with no diagonal, rows sorted, no duplicates. This
/// is what both feral's `CscPattern` and METIS's `xadj/adjncy` take.
#[derive(Debug, Clone)]
pub struct Pattern {
    pub n: usize,
    pub col_ptr: Vec<i32>,
    pub row_idx: Vec<i32>,
}

impl Pattern {
    /// Build from undirected edges `(i, j)`; self-loops and duplicates are dropped.
    pub fn from_edges(n: usize, edges: Vec<(usize, usize)>) -> Pattern {
        let mut cols: Vec<Vec<i32>> = vec![Vec::new(); n];
        for (i, j) in edges {
            if i != j {
                cols[j].push(i as i32);
                cols[i].push(j as i32);
            }
        }
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0i32);
        for c in &mut cols {
            c.sort_unstable();
            c.dedup();
            row_idx.extend_from_slice(c);
            col_ptr.push(i32::try_from(row_idx.len()).expect("nnz fits in i32"));
        }
        Pattern {
            n,
            col_ptr,
            row_idx,
        }
    }
}

/// Load `.bin` (rivrs bench format) or `.mtx` (Matrix Market), as `A + A^T`.
pub fn load(path: &Path) -> anyhow::Result<Pattern> {
    match path.extension().and_then(|e| e.to_str()) {
        Some("bin") => load_bin(path),
        Some("mtx") => load_mtx(path),
        _ => anyhow::bail!("unknown matrix format: {}", path.display()),
    }
}

fn load_bin(path: &Path) -> anyhow::Result<Pattern> {
    use std::io::Read;
    let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut read_i64s = |k: usize| -> anyhow::Result<Vec<i64>> {
        let mut b = vec![0u8; 8 * k];
        f.read_exact(&mut b)?;
        Ok(b.as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect())
    };
    let h = read_i64s(3)?;
    let (n, nnz) = (h[0] as usize, h[1] as usize);
    let rows = read_i64s(nnz)?;
    let cols = read_i64s(nnz)?;
    let edges = rows
        .iter()
        .zip(&cols)
        .map(|(&r, &c)| (r as usize, c as usize))
        .collect();
    Ok(Pattern::from_edges(n, edges))
}

fn load_mtx(path: &Path) -> anyhow::Result<Pattern> {
    let a = rivrs_sparse::io::mtx::load_mtx(path).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let s = a.symbolic();
    let mut edges = Vec::new();
    for j in 0..s.ncols() {
        for &i in s.row_idx_of_col_raw(j) {
            edges.push((i, j));
        }
    }
    Ok(Pattern::from_edges(s.nrows(), edges))
}

#[cfg(test)]
pub(crate) fn grid2d(k: usize) -> Pattern {
    let n = k * k;
    let mut edges = Vec::new();
    for j in 0..n {
        let (r, c) = (j / k, j % k);
        if c + 1 < k {
            edges.push((j, j + 1));
        }
        if r + 1 < k {
            edges.push((j, j + k));
        }
    }
    Pattern::from_edges(n, edges)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_pattern_is_symmetric_offdiag() {
        let p = grid2d(10);
        assert_eq!(p.n, 100);
        assert_eq!(p.col_ptr[100], 360);
        for j in 0..p.n {
            for &i in &p.row_idx[p.col_ptr[j] as usize..p.col_ptr[j + 1] as usize] {
                assert_ne!(i as usize, j, "diagonal entry in column {j}");
                let col_i =
                    &p.row_idx[p.col_ptr[i as usize] as usize..p.col_ptr[i as usize + 1] as usize];
                assert!(col_i.contains(&(j as i32)), "({i},{j}) has no mirror");
            }
        }
    }
}
