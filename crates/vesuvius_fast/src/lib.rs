//! Selective Rust (`PyO3 + rayon`) acceleration kernels for Vesuvius Challenge Round-10
//! physics-fixed geometry and CT registration primitives.
//!
//! Python (`vesuvius_lab.round10_foundation`) remains the canonical scientific reference.
//! Every function here preserves IEEE-754 `f64` parity and exact discrete decision/abstention
//! equality with the Python reference implementation.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use std::cmp::Ordering;

#[inline]
fn round_ties_even_dec(val: f64, decimals: i32) -> f64 {
    let scale = 10_f64.powi(decimals);
    (val * scale).round_ties_even() / scale
}

#[inline]
fn exact_linear_percentile_f64(vals: &[f64], q_pct: f64) -> Option<f64> {
    let mut fin: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if fin.is_empty() {
        return None;
    }
    fin.sort_unstable_by(|a, b| a.total_cmp(b));
    let n = fin.len();
    if n == 1 {
        return Some(fin[0]);
    }
    let pos = (q_pct / 100.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    Some(fin[lo] + frac * (fin[hi] - fin[lo]))
}

#[inline]
fn exact_median_f64(vals: &mut [f64]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        vals[mid]
    } else {
        let hi = vals[mid];
        let lo = vals[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    }
}

#[inline(always)]
fn emit_trilinear_corners(
    z: f64,
    y: f64,
    x: f64,
    weight_eps: f64,
    pos_out: &mut Vec<i64>,
    pot_out: Option<&mut Vec<i64>>,
) {
    if !(z.is_finite() && y.is_finite() && x.is_finite()) {
        return;
    }
    let cz0 = z.floor() as i64;
    let cy0 = y.floor() as i64;
    let cx0 = x.floor() as i64;
    let frz = z - (cz0 as f64);
    let fry = y - (cy0 as f64);
    let frx = x - (cx0 as f64);
    let wz = [1.0 - frz, frz];
    let wy = [1.0 - fry, fry];
    let wx = [1.0 - frx, frx];

    match pot_out {
        Some(pot) => {
            for dz in 0..2i64 {
                let cz_bits = ((cz0 + dz) & 0xFFFFF) << 40;
                let wz_d = wz[dz as usize];
                for dy in 0..2i64 {
                    let cy_bits = cz_bits | (((cy0 + dy) & 0xFFFFF) << 20);
                    let wzy = wz_d * wy[dy as usize];
                    for dx in 0..2i64 {
                        let packed = cy_bits | ((cx0 + dx) & 0xFFFFF);
                        pot.push(packed);
                        if wzy * wx[dx as usize] > weight_eps {
                            pos_out.push(packed);
                        }
                    }
                }
            }
        }
        None => {
            for dz in 0..2i64 {
                let cz_bits = ((cz0 + dz) & 0xFFFFF) << 40;
                let wz_d = wz[dz as usize];
                for dy in 0..2i64 {
                    let cy_bits = cz_bits | (((cy0 + dy) & 0xFFFFF) << 20);
                    let wzy = wz_d * wy[dy as usize];
                    for dx in 0..2i64 {
                        if wzy * wx[dx as usize] > weight_eps {
                            let packed = cy_bits | ((cx0 + dx) & 0xFFFFF);
                            pos_out.push(packed);
                        }
                    }
                }
            }
        }
    }
}

#[inline]
fn sorted_intersection_len(a: &[i64], b: &[i64]) -> usize {
    let (mut i, mut j, mut count) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
        }
    }
    count
}

fn merge_dedup_chunks(chunks: Vec<Vec<i64>>) -> Vec<i64> {
    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut merged = Vec::with_capacity(total);
    for mut c in chunks {
        merged.append(&mut c);
    }
    merged.par_sort_unstable();
    merged.dedup();
    merged
}

#[inline(always)]
fn cross_norm(a: [f64; 3], b: [f64; 3]) -> f64 {
    let cx = a[1] * b[2] - a[2] * b[1];
    let cy = a[2] * b[0] - a[0] * b[2];
    let cz = a[0] * b[1] - a[1] * b[0];
    (cx * cx + cy * cy + cz * cz).sqrt()
}

#[inline(always)]
fn trilinear_source_contribs_bounded(
    z: f64,
    y: f64,
    x: f64,
    nz: i64,
    ny: i64,
    nx: i64,
    cb: f64,
    out: &mut [(i64, f64); 8],
) -> usize {
    if !z.is_finite()
        || !y.is_finite()
        || !x.is_finite()
        || z < 0.0
        || y < 0.0
        || x < 0.0
        || z > (nz - 1) as f64
        || y > (ny - 1) as f64
        || x > (nx - 1) as f64
    {
        return 0;
    }
    let z0 = z.floor() as i64;
    let y0 = y.floor() as i64;
    let x0 = x.floor() as i64;
    let dz = z - (z0 as f64);
    let dy = y - (y0 as f64);
    let dx = x - (x0 as f64);
    let z1 = (z0 + 1).min(nz - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let z_pairs = [(z0, 1.0 - dz), (z1, dz)];
    let y_pairs = [(y0, 1.0 - dy), (y1, dy)];
    let x_pairs = [(x0, 1.0 - dx), (x1, dx)];
    let mut len = 0usize;
    for &(iz, wz) in &z_pairs {
        if wz <= 1e-12 {
            continue;
        }
        for &(iy, wy) in &y_pairs {
            if wy <= 1e-12 {
                continue;
            }
            let wzy = wz * wy;
            for &(ix, wx) in &x_pairs {
                let w = wzy * wx * cb;
                if w <= 1e-12 {
                    continue;
                }
                let vid = (iz * ny + iy) * nx + ix;
                let mut merged = false;
                for entry in out[..len].iter_mut() {
                    if entry.0 == vid {
                        entry.1 += w;
                        merged = true;
                        break;
                    }
                }
                if !merged {
                    out[len] = (vid, w);
                    len += 1;
                }
            }
        }
    }
    len
}

#[inline]
fn sort_coalesce_normalize(entries: &mut Vec<(i64, f64)>, normalize: bool) -> f64 {
    if entries.is_empty() {
        return 0.0;
    }
    entries.sort_unstable_by_key(|e| e.0);
    let mut w_idx = 0usize;
    for r_idx in 1..entries.len() {
        if entries[r_idx].0 == entries[w_idx].0 {
            entries[w_idx].1 += entries[r_idx].1;
        } else {
            w_idx += 1;
            entries[w_idx] = entries[r_idx];
        }
    }
    entries.truncate(w_idx + 1);
    let total: f64 = entries.iter().map(|e| e.1).sum();
    if normalize && total > 0.0 {
        let inv = 1.0 / total;
        for e in entries.iter_mut() {
            e.1 *= inv;
        }
    }
    total
}

#[inline]
fn sorted_weighted_overlap(a: &[(i64, f64)], b: &[(i64, f64)]) -> (f64, f64, f64, f64) {
    let (mut i, mut j) = (0usize, 0usize);
    let (mut a_sh, mut b_sh, mut s_num, mut s_den) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            Ordering::Less => {
                s_den += a[i].1;
                i += 1;
            }
            Ordering::Greater => {
                s_den += b[j].1;
                j += 1;
            }
            Ordering::Equal => {
                let wa = a[i].1;
                let wb = b[j].1;
                a_sh += wa;
                b_sh += wb;
                s_num += wa.min(wb);
                s_den += wa.max(wb);
                i += 1;
                j += 1;
            }
        }
    }
    while i < a.len() {
        s_den += a[i].1;
        i += 1;
    }
    while j < b.len() {
        s_den += b[j].1;
        j += 1;
    }
    (a_sh, b_sh, s_num, s_den)
}

#[inline]
fn safe_pearson_f64(x: &[f64], y: &[f64]) -> Option<f64> {
    let mut n = 0usize;
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    for (&xv, &yv) in x.iter().zip(y.iter()) {
        if xv.is_finite() && yv.is_finite() {
            n += 1;
            sx += xv;
            sy += yv;
        }
    }
    if n < 4 {
        return None;
    }
    let inv_n = 1.0 / (n as f64);
    let mx = sx * inv_n;
    let my = sy * inv_n;
    let mut vx = 0.0f64;
    let mut vy = 0.0f64;
    let mut cov = 0.0f64;
    for (&xv, &yv) in x.iter().zip(y.iter()) {
        if xv.is_finite() && yv.is_finite() {
            let dx = xv - mx;
            let dy = yv - my;
            vx += dx * dx;
            vy += dy * dy;
            cov += dx * dy;
        }
    }
    let std_x = (vx * inv_n).sqrt();
    let std_y = (vy * inv_n).sqrt();
    if std_x < 1e-9 || std_y < 1e-9 {
        return None;
    }
    Some((cov * inv_n) / (std_x * std_y))
}

/// Return unique sorted 64-bit packed voxel IDs for either positive-weight (`w > weight_eps`)
/// or all 8 trilinear corners of an `(N, 3)` `float64` point array.
#[pyfunction]
#[pyo3(signature = (pts_n3, positive_weight_only=true, weight_eps=1e-9))]
fn pack_trilinear_corners_f64<'py>(
    py: Python<'py>,
    pts_n3: PyReadonlyArray2<'py, f64>,
    positive_weight_only: bool,
    weight_eps: f64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let arr = pts_n3.as_array();
    let shape = arr.shape();
    if shape[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "pts_n3 must have shape (N, 3), got ({}, {})",
            shape[0], shape[1]
        )));
    }
    let n = shape[0];
    if n == 0 {
        return Ok(PyArray1::from_vec(py, Vec::new()));
    }

    let owned_buf: Vec<f64>;
    let flat: &[f64] = match arr.as_slice() {
        Some(s) => s,
        None => {
            owned_buf = arr.iter().copied().collect();
            &owned_buf
        }
    };

    let result = py.detach(|| {
        let chunk_pts = 32_768usize;
        let chunks: Vec<Vec<i64>> = flat
            .par_chunks(chunk_pts * 3)
            .map(|chunk| {
                let n_pts = chunk.len() / 3;
                let mut local = Vec::with_capacity(n_pts * 8);
                if positive_weight_only {
                    for p in chunk.chunks_exact(3) {
                        emit_trilinear_corners(p[0], p[1], p[2], weight_eps, &mut local, None);
                    }
                } else {
                    for p in chunk.chunks_exact(3) {
                        // Emit all 8 corners without weight filtering
                        let (z, y, x) = (p[0], p[1], p[2]);
                        if !(z.is_finite() && y.is_finite() && x.is_finite()) {
                            continue;
                        }
                        let cz0 = z.floor() as i64;
                        let cy0 = y.floor() as i64;
                        let cx0 = x.floor() as i64;
                        for dz in 0..2i64 {
                            let cz_bits = ((cz0 + dz) & 0xFFFFF) << 40;
                            for dy in 0..2i64 {
                                let cy_bits = cz_bits | (((cy0 + dy) & 0xFFFFF) << 20);
                                for dx in 0..2i64 {
                                    local.push(cy_bits | ((cx0 + dx) & 0xFFFFF));
                                }
                            }
                        }
                    }
                }
                local.sort_unstable();
                local.dedup();
                local
            })
            .collect();
        merge_dedup_chunks(chunks)
    });

    Ok(PyArray1::from_vec(py, result))
}

/// Fused streaming trilinear source-voxel overlap and 3D separation between adjacent surfaces A & B.
#[pyfunction]
#[pyo3(signature = (pts_a_zyx, nrm_a_zyx, delta_a, pts_b_zyx, nrm_b_zyx, delta_b, nu_offsets, joint_mask, voxel_um=8.64, weight_eps=1e-9))]
#[allow(clippy::too_many_arguments)]
fn compute_positive_weight_trilinear_overlap_f64<'py>(
    py: Python<'py>,
    pts_a_zyx: PyReadonlyArray3<'py, f64>,
    nrm_a_zyx: PyReadonlyArray3<'py, f64>,
    delta_a: PyReadonlyArray2<'py, f64>,
    pts_b_zyx: PyReadonlyArray3<'py, f64>,
    nrm_b_zyx: PyReadonlyArray3<'py, f64>,
    delta_b: PyReadonlyArray2<'py, f64>,
    nu_offsets: PyReadonlyArray1<'py, f64>,
    joint_mask: PyReadonlyArray2<'py, bool>,
    voxel_um: f64,
    weight_eps: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let pa_arr = pts_a_zyx.as_array();
    let na_arr = nrm_a_zyx.as_array();
    let da_arr = delta_a.as_array();
    let pb_arr = pts_b_zyx.as_array();
    let nb_arr = nrm_b_zyx.as_array();
    let db_arr = delta_b.as_array();
    let nu_arr = nu_offsets.as_array();
    let jm_arr = joint_mask.as_array();

    let h = pa_arr.shape()[0];
    let w = pa_arr.shape()[1];
    if pa_arr.shape()[2] != 3
        || na_arr.shape() != [h, w, 3]
        || pb_arr.shape() != [h, w, 3]
        || nb_arr.shape() != [h, w, 3]
        || da_arr.shape() != [h, w]
        || db_arr.shape() != [h, w]
        || jm_arr.shape() != [h, w]
    {
        return Err(PyValueError::new_err(
            "Input arrays must share matching (H, W, 3) / (H, W) shapes",
        ));
    }

    let pa_own: Vec<f64>;
    let pa_s = match pa_arr.as_slice() {
        Some(s) => s,
        None => {
            pa_own = pa_arr.iter().copied().collect();
            &pa_own
        }
    };
    let na_own: Vec<f64>;
    let na_s = match na_arr.as_slice() {
        Some(s) => s,
        None => {
            na_own = na_arr.iter().copied().collect();
            &na_own
        }
    };
    let da_own: Vec<f64>;
    let da_s = match da_arr.as_slice() {
        Some(s) => s,
        None => {
            da_own = da_arr.iter().copied().collect();
            &da_own
        }
    };
    let pb_own: Vec<f64>;
    let pb_s = match pb_arr.as_slice() {
        Some(s) => s,
        None => {
            pb_own = pb_arr.iter().copied().collect();
            &pb_own
        }
    };
    let nb_own: Vec<f64>;
    let nb_s = match nb_arr.as_slice() {
        Some(s) => s,
        None => {
            nb_own = nb_arr.iter().copied().collect();
            &nb_own
        }
    };
    let db_own: Vec<f64>;
    let db_s = match db_arr.as_slice() {
        Some(s) => s,
        None => {
            db_own = db_arr.iter().copied().collect();
            &db_own
        }
    };
    let nu_vec: Vec<f64> = nu_arr.iter().copied().collect();
    let jm_own: Vec<bool>;
    let jm_s = match jm_arr.as_slice() {
        Some(s) => s,
        None => {
            jm_own = jm_arr.iter().copied().collect();
            &jm_own
        }
    };

    let n_pix = h * w;
    let out = py.detach(|| {
        // Chunk rows so each thread deduplicates in L2/L3 cache (minimizing peak RAM)
        let rows_per_chunk = 32usize;
        let row_chunks: Vec<(usize, usize)> = (0..h)
            .step_by(rows_per_chunk)
            .map(|r0| (r0, (r0 + rows_per_chunk).min(h)))
            .collect();

        let partial: Vec<(Vec<f64>, Vec<f64>, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>)> = row_chunks
            .into_par_iter()
            .map(|(r0, r1)| {
                let approx = ((r1 - r0) * w).min(n_pix);
                let mut euc_local = Vec::with_capacity(approx);
                let mut sgn_local = Vec::with_capacity(approx);
                let mut pos_a_local = Vec::with_capacity(approx * 2);
                let mut pot_a_local = Vec::with_capacity(approx * 2);
                let mut pos_b_local = Vec::with_capacity(approx * 2);
                let mut pot_b_local = Vec::with_capacity(approx * 2);

                for idx in (r0 * w)..(r1 * w) {
                    if !jm_s[idx] {
                        continue;
                    }
                    let base = idx * 3;
                    let d_a = da_s[idx];
                    let d_b = db_s[idx];
                    let naz = na_s[base];
                    let nay = na_s[base + 1];
                    let nax = na_s[base + 2];
                    let nbz = nb_s[base];
                    let nby = nb_s[base + 1];
                    let nbx = nb_s[base + 2];

                    let paz = pa_s[base] + d_a * naz;
                    let pay = pa_s[base + 1] + d_a * nay;
                    let pax = pa_s[base + 2] + d_a * nax;

                    let pbz = pb_s[base] + d_b * nbz;
                    let pby = pb_s[base + 1] + d_b * nby;
                    let pbx = pb_s[base + 2] + d_b * nbx;

                    let dz = pbz - paz;
                    let dy = pby - pay;
                    let dx = pbx - pax;

                    euc_local.push((dz * dz + dy * dy + dx * dx).sqrt() * voxel_um);
                    sgn_local.push((dz * naz + dy * nay + dx * nax) * voxel_um);

                    for &nu in &nu_vec {
                        emit_trilinear_corners(
                            paz + nu * naz,
                            pay + nu * nay,
                            pax + nu * nax,
                            weight_eps,
                            &mut pos_a_local,
                            Some(&mut pot_a_local),
                        );
                        emit_trilinear_corners(
                            pbz + nu * nbz,
                            pby + nu * nby,
                            pbx + nu * nbx,
                            weight_eps,
                            &mut pos_b_local,
                            Some(&mut pot_b_local),
                        );
                    }
                }

                pos_a_local.sort_unstable();
                pos_a_local.dedup();
                pot_a_local.sort_unstable();
                pot_a_local.dedup();
                pos_b_local.sort_unstable();
                pos_b_local.dedup();
                pot_b_local.sort_unstable();
                pot_b_local.dedup();

                (
                    euc_local,
                    sgn_local,
                    pos_a_local,
                    pot_a_local,
                    pos_b_local,
                    pot_b_local,
                )
            })
            .collect();

        let n_joint: usize = partial.iter().map(|p| p.0.len()).sum();
        if n_joint == 0 {
            return None;
        }

        let mut euc_all = Vec::with_capacity(n_joint);
        let mut sgn_all = Vec::with_capacity(n_joint);
        let mut pos_a_chunks = Vec::with_capacity(partial.len());
        let mut pot_a_chunks = Vec::with_capacity(partial.len());
        let mut pos_b_chunks = Vec::with_capacity(partial.len());
        let mut pot_b_chunks = Vec::with_capacity(partial.len());

        for (mut e, mut s, pa_c, pta_c, pb_c, ptb_c) in partial {
            euc_all.append(&mut e);
            sgn_all.append(&mut s);
            pos_a_chunks.push(pa_c);
            pot_a_chunks.push(pta_c);
            pos_b_chunks.push(pb_c);
            pot_b_chunks.push(ptb_c);
        }

        let euc_p50 = exact_median_f64(&mut euc_all);
        let sgn_p50 = exact_median_f64(&mut sgn_all);
        drop(euc_all);
        drop(sgn_all);

        let pos_a = merge_dedup_chunks(pos_a_chunks);
        let pos_b = merge_dedup_chunks(pos_b_chunks);
        let pos_inter = sorted_intersection_len(&pos_a, &pos_b);
        let pos_union = pos_a.len() + pos_b.len() - pos_inter;
        let n_pos_a = pos_a.len();
        let n_pos_b = pos_b.len();
        drop(pos_a);
        drop(pos_b);

        let pot_a = merge_dedup_chunks(pot_a_chunks);
        let pot_b = merge_dedup_chunks(pot_b_chunks);
        let pot_inter = sorted_intersection_len(&pot_a, &pot_b);
        let n_pot_a = pot_a.len();

        Some((
            n_joint,
            euc_p50,
            sgn_p50,
            pos_inter,
            pos_union,
            n_pos_a,
            n_pos_b,
            pot_inter,
            n_pot_a,
        ))
    });

    let dict = PyDict::new(py);
    match out {
        None => {
            dict.set_item("status", "INSUFFICIENT_JOINT_SUPPORT")?;
            dict.set_item("euclidean_sep_um_p50", py.None())?;
            dict.set_item("signed_normal_sep_um_p50", py.None())?;
            dict.set_item("positive_weight_dir_a_frac", py.None())?;
            dict.set_item("positive_weight_dir_b_frac", py.None())?;
            dict.set_item("positive_weight_symmetric_jaccard", py.None())?;
            dict.set_item("potential_8corner_dir_a_frac", py.None())?;
        }
        Some((
            n_joint,
            euc_p50,
            sgn_p50,
            pos_inter,
            pos_union,
            n_pos_a,
            n_pos_b,
            pot_inter,
            n_pot_a,
        )) => {
            let dir_a = (pos_inter as f64) / (n_pos_a.max(1) as f64);
            let dir_b = (pos_inter as f64) / (n_pos_b.max(1) as f64);
            let jaccard = (pos_inter as f64) / (pos_union.max(1) as f64);
            let pot_dir_a = (pot_inter as f64) / (n_pot_a.max(1) as f64);

            dict.set_item("status", "OK")?;
            dict.set_item("n_joint_points", n_joint)?;
            dict.set_item("euclidean_sep_um_p50", round_ties_even_dec(euc_p50, 4))?;
            dict.set_item("signed_normal_sep_um_p50", round_ties_even_dec(sgn_p50, 4))?;
            dict.set_item("positive_weight_dir_a_frac", round_ties_even_dec(dir_a, 6))?;
            dict.set_item("positive_weight_dir_b_frac", round_ties_even_dec(dir_b, 6))?;
            dict.set_item(
                "positive_weight_symmetric_jaccard",
                round_ties_even_dec(jaccard, 6),
            )?;
            dict.set_item(
                "potential_8corner_dir_a_frac",
                round_ties_even_dec(pot_dir_a, 6),
            )?;
            dict.set_item("n_positive_voxels_a", n_pos_a)?;
            dict.set_item("n_potential_8corner_voxels_a", n_pot_a)?;
        }
    }
    Ok(dict)
}

/// Exhaustive all-integer-lag masked NCC sweep (`f64` two-pass, zero heap allocation per lag).
#[pyfunction]
#[pyo3(signature = (src, m_src, ref_arr, m_ref, max_lag_px, min_joint_px=64, second_peak_min_dist_px=3.0))]
#[allow(clippy::too_many_arguments)]
fn best_integer_lag_ncc_f64<'py>(
    py: Python<'py>,
    src: PyReadonlyArray2<'py, f64>,
    m_src: PyReadonlyArray2<'py, bool>,
    ref_arr: PyReadonlyArray2<'py, f64>,
    m_ref: PyReadonlyArray2<'py, bool>,
    max_lag_px: i64,
    min_joint_px: usize,
    second_peak_min_dist_px: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let a_arr = src.as_array();
    let ma_arr = m_src.as_array();
    let b_arr = ref_arr.as_array();
    let mb_arr = m_ref.as_array();

    let h = a_arr.shape()[0];
    let w = a_arr.shape()[1];
    if ma_arr.shape() != [h, w] || b_arr.shape() != [h, w] || mb_arr.shape() != [h, w] {
        return Err(PyValueError::new_err(
            "src, m_src, ref_arr, and m_ref must all have identical (H, W) shapes",
        ));
    }
    if max_lag_px < 0 {
        return Err(PyValueError::new_err("max_lag_px must be >= 0"));
    }

    let a_own: Vec<f64>;
    let a_s = match a_arr.as_slice() {
        Some(s) => s,
        None => {
            a_own = a_arr.iter().copied().collect();
            &a_own
        }
    };
    let b_own: Vec<f64>;
    let b_s = match b_arr.as_slice() {
        Some(s) => s,
        None => {
            b_own = b_arr.iter().copied().collect();
            &b_own
        }
    };
    let ma_own: Vec<bool>;
    let ma_s = match ma_arr.as_slice() {
        Some(s) => s,
        None => {
            ma_own = ma_arr.iter().copied().collect();
            &ma_own
        }
    };
    let mb_own: Vec<bool>;
    let mb_s = match mb_arr.as_slice() {
        Some(s) => s,
        None => {
            mb_own = mb_arr.iter().copied().collect();
            &mb_own
        }
    };

    let rad = max_lag_px as isize;
    let side = (2 * rad + 1) as usize;
    let min_h = 4usize.max(h / 2);
    let min_w = 4usize.max(w / 2);

    let res = py.detach(|| {
        let ncc_grid: Vec<f64> = (0..(side * side))
            .into_par_iter()
            .map(|idx| {
                let dy = (idx / side) as isize - rad;
                let dx = (idx % side) as isize - rad;

                let y0_s = (-dy).max(0) as usize;
                let y1_s = (h as isize - dy).min(h as isize).max(0) as usize;
                let y0_r = dy.max(0) as usize;
                let ny = y1_s.saturating_sub(y0_s);
                if ny < min_h {
                    return f64::NAN;
                }

                let x0_s = (-dx).max(0) as usize;
                let x1_s = (w as isize - dx).min(w as isize).max(0) as usize;
                let x0_r = dx.max(0) as usize;
                let nx = x1_s.saturating_sub(x0_s);
                if nx < min_w {
                    return f64::NAN;
                }

                let mut count = 0usize;
                let mut sum_a = 0.0f64;
                let mut sum_b = 0.0f64;
                for r in 0..ny {
                    let row_s = (y0_s + r) * w + x0_s;
                    let row_r = (y0_r + r) * w + x0_r;
                    let a_row = &a_s[row_s..row_s + nx];
                    let b_row = &b_s[row_r..row_r + nx];
                    let ma_row = &ma_s[row_s..row_s + nx];
                    let mb_row = &mb_s[row_r..row_r + nx];
                    for c in 0..nx {
                        if ma_row[c] && mb_row[c] {
                            count += 1;
                            sum_a += a_row[c];
                            sum_b += b_row[c];
                        }
                    }
                }
                if count < min_joint_px {
                    return f64::NAN;
                }

                let inv_n = 1.0 / (count as f64);
                let mean_a = sum_a * inv_n;
                let mean_b = sum_b * inv_n;

                let mut var_a = 0.0f64;
                let mut var_b = 0.0f64;
                let mut cov = 0.0f64;
                for r in 0..ny {
                    let row_s = (y0_s + r) * w + x0_s;
                    let row_r = (y0_r + r) * w + x0_r;
                    let a_row = &a_s[row_s..row_s + nx];
                    let b_row = &b_s[row_r..row_r + nx];
                    let ma_row = &ma_s[row_s..row_s + nx];
                    let mb_row = &mb_s[row_r..row_r + nx];
                    for c in 0..nx {
                        if ma_row[c] && mb_row[c] {
                            let da = a_row[c] - mean_a;
                            let db = b_row[c] - mean_b;
                            var_a += da * da;
                            var_b += db * db;
                            cov += da * db;
                        }
                    }
                }

                let sa = (var_a * inv_n).sqrt();
                let sb = (var_b * inv_n).sqrt();
                if sa < 1e-5 || sb < 1e-5 {
                    return f64::NAN;
                }
                round_ties_even_dec((cov * inv_n) / (sa * sb), 12)
            })
            .collect();

        // Deterministic row-major nanargmax (matches np.nanargmax tie-breaking)
        let mut best_idx: Option<usize> = None;
        let mut best_r = f64::NEG_INFINITY;
        for (i, &val) in ncc_grid.iter().enumerate() {
            if val.is_finite() && (best_idx.is_none() || val > best_r) {
                best_r = val;
                best_idx = Some(i);
            }
        }
        let b_idx = best_idx?;
        let by = (b_idx / side) as isize;
        let bx = (b_idx % side) as isize;
        let best_dy = by - rad;
        let best_dx = bx - rad;

        let zero_val = ncc_grid[(rad as usize) * side + (rad as usize)];
        let zero_r = if zero_val.is_finite() {
            Some(zero_val)
        } else {
            None
        };

        let mut second_r: Option<f64> = None;
        for (i, &val) in ncc_grid.iter().enumerate() {
            if !val.is_finite() {
                continue;
            }
            let dy = (i / side) as isize - rad;
            let dx = (i % side) as isize - rad;
            let dist = ((dy - best_dy) as f64).hypot((dx - best_dx) as f64);
            if dist >= second_peak_min_dist_px {
                second_r = Some(match second_r {
                    Some(prev) => prev.max(val),
                    None => val,
                });
            }
        }
        let margin = second_r.map(|s| best_r - s);
        Some((best_dy, best_dx, best_r, zero_r, second_r, margin))
    });

    let dict = PyDict::new(py);
    match res {
        None => {
            dict.set_item("best_lag", py.None())?;
            dict.set_item("best_ncc", py.None())?;
            dict.set_item("zero_lag_ncc", py.None())?;
            dict.set_item("second_peak_ncc", py.None())?;
            dict.set_item("peak_margin", py.None())?;
        }
        Some((best_dy, best_dx, best_r, zero_r, second_r, margin)) => {
            let lag_list = PyList::new(py, [best_dy as i64, best_dx as i64])?;
            dict.set_item("best_lag", lag_list)?;
            dict.set_item("best_ncc", round_ties_even_dec(best_r, 6))?;
            match zero_r {
                Some(v) => dict.set_item("zero_lag_ncc", round_ties_even_dec(v, 6))?,
                None => dict.set_item("zero_lag_ncc", py.None())?,
            }
            match second_r {
                Some(v) => dict.set_item("second_peak_ncc", round_ties_even_dec(v, 6))?,
                None => dict.set_item("second_peak_ncc", py.None())?,
            }
            match margin {
                Some(v) => dict.set_item("peak_margin", round_ties_even_dec(v, 6))?,
                None => dict.set_item("peak_margin", py.None())?,
            }
        }
    }
    Ok(dict)
}

/// Single-pass pitch-invariant triangulated 3D surface area & adjacent-interval arc integrator.
#[pyfunction]
#[pyo3(signature = (pts_zyx, valid_mask, voxel_um))]
fn compute_triangulated_sheet_area_and_arc_f64<'py>(
    py: Python<'py>,
    pts_zyx: PyReadonlyArray3<'py, f64>,
    valid_mask: PyReadonlyArray2<'py, bool>,
    voxel_um: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let p_arr = pts_zyx.as_array();
    let v_arr = valid_mask.as_array();
    let hz = p_arr.shape()[0];
    let ws = p_arr.shape()[1];
    if p_arr.shape()[2] != 3 || v_arr.shape() != [hz, ws] {
        return Err(PyValueError::new_err(
            "pts_zyx must be (Hz, Ws, 3) and valid_mask must be (Hz, Ws)",
        ));
    }

    let p_own: Vec<f64>;
    let p_s = match p_arr.as_slice() {
        Some(s) => s,
        None => {
            p_own = p_arr.iter().copied().collect();
            &p_own
        }
    };
    let v_own: Vec<bool>;
    let v_s = match v_arr.as_slice() {
        Some(s) => s,
        None => {
            v_own = v_arr.iter().copied().collect();
            &v_own
        }
    };

    let dx_mm = voxel_um / 1000.0;
    let dx_mm2 = dx_mm * dx_mm;

    let (n_valid_cells, median_arc_mm, mean_arc_mm, tri_area_mm2) = py.detach(|| {
        let row_stats: Vec<(f64, bool, f64, usize)> = (0..hz)
            .into_par_iter()
            .map(|r| {
                let mut row_arc = 0.0f64;
                let mut has_valid_seg = false;
                if ws >= 2 {
                    let row_v = r * ws;
                    for c in 0..(ws - 1) {
                        if v_s[row_v + c] && v_s[row_v + c + 1] {
                            has_valid_seg = true;
                            let b0 = (row_v + c) * 3;
                            let b1 = (row_v + c + 1) * 3;
                            let dz = p_s[b1] - p_s[b0];
                            let dy = p_s[b1 + 1] - p_s[b0 + 1];
                            let dx = p_s[b1 + 2] - p_s[b0 + 2];
                            row_arc += (dz * dz + dy * dy + dx * dx).sqrt() * dx_mm;
                        }
                    }
                }

                let mut row_area = 0.0f64;
                let mut row_cells = 0usize;
                if r + 1 < hz && ws >= 2 {
                    let rv0 = r * ws;
                    let rv1 = (r + 1) * ws;
                    for c in 0..(ws - 1) {
                        if v_s[rv0 + c]
                            && v_s[rv0 + c + 1]
                            && v_s[rv1 + c]
                            && v_s[rv1 + c + 1]
                        {
                            row_cells += 1;
                            let i00 = (rv0 + c) * 3;
                            let i01 = (rv0 + c + 1) * 3;
                            let i10 = (rv1 + c) * 3;
                            let i11 = (rv1 + c + 1) * 3;
                            let v01 = [
                                p_s[i01] - p_s[i00],
                                p_s[i01 + 1] - p_s[i00 + 1],
                                p_s[i01 + 2] - p_s[i00 + 2],
                            ];
                            let v11 = [
                                p_s[i11] - p_s[i00],
                                p_s[i11 + 1] - p_s[i00 + 1],
                                p_s[i11 + 2] - p_s[i00 + 2],
                            ];
                            let v10 = [
                                p_s[i10] - p_s[i00],
                                p_s[i10 + 1] - p_s[i00 + 1],
                                p_s[i10 + 2] - p_s[i00 + 2],
                            ];
                            let a1 = 0.5 * cross_norm(v01, v11);
                            let a2 = 0.5 * cross_norm(v11, v10);
                            row_area += (a1 + a2) * dx_mm2;
                        }
                    }
                }

                (row_arc, has_valid_seg, row_area, row_cells)
            })
            .collect();

        let mut valid_arcs: Vec<f64> = Vec::with_capacity(hz);
        let mut total_area = 0.0f64;
        let mut total_cells = 0usize;
        for (arc, has_seg, area, cells) in row_stats {
            if has_seg {
                valid_arcs.push(arc);
            }
            total_area += area;
            total_cells += cells;
        }

        let (med_arc, mean_arc) = if valid_arcs.is_empty() {
            (0.0, 0.0)
        } else {
            let mean = valid_arcs.iter().sum::<f64>() / (valid_arcs.len() as f64);
            let med = exact_median_f64(&mut valid_arcs);
            (med, mean)
        };
        (total_cells, med_arc, mean_arc, total_area)
    });

    let tri_area_cm2 = tri_area_mm2 / 100.0;
    let dict = PyDict::new(py);
    dict.set_item("n_z_intervals", hz.saturating_sub(1))?;
    dict.set_item("n_s_intervals", ws.saturating_sub(1))?;
    dict.set_item("n_valid_quad_cells", n_valid_cells)?;
    dict.set_item("median_arc_length_mm", round_ties_even_dec(median_arc_mm, 6))?;
    dict.set_item("mean_arc_length_mm", round_ties_even_dec(mean_arc_mm, 6))?;
    dict.set_item(
        "triangulated_track_area_mm2",
        round_ties_even_dec(tri_area_mm2, 6),
    )?;
    dict.set_item(
        "triangulated_track_area_cm2",
        round_ties_even_dec(tri_area_cm2, 6),
    )?;
    Ok(dict)
}

/// Exact per-pixel B3-2 max-contributor source-voxel attribution, tie-splitting, crop-blend
/// weighting, and exclusive-source thin-shell recomputation (`turn10a_operators.b3_max_contributor_attribution`).
#[pyfunction]
#[pyo3(signature = (
    mid_pos_a,
    unit_nrm_a,
    pred_a,
    valid_sup_3d_a,
    sup_2d_a,
    depths_a,
    da_idx,
    req_idx_a,
    mid_pos_b,
    unit_nrm_b,
    pred_b,
    valid_sup_3d_b,
    sup_2d_b,
    depths_b,
    db_idx,
    req_idx_b,
    common_mask_a,
    vol_nz,
    vol_ny,
    vol_nx,
    du=0,
    dv=0,
    pitch_um=8.64,
    required_stack_half_vx=8,
    tie_atol=1e-7,
    min_exclusive_support_frac=0.20,
    window_spec="±2.0_vx",
    cb_a=None,
    cb_b=None,
))]
#[allow(clippy::too_many_arguments)]
fn b3_max_contributor_attribution_f64<'py>(
    py: Python<'py>,
    mid_pos_a: PyReadonlyArray3<'py, f64>,
    unit_nrm_a: PyReadonlyArray3<'py, f64>,
    pred_a: PyReadonlyArray3<'py, f64>,
    valid_sup_3d_a: PyReadonlyArray3<'py, bool>,
    sup_2d_a: PyReadonlyArray2<'py, bool>,
    depths_a: PyReadonlyArray1<'py, f64>,
    da_idx: PyReadonlyArray1<'py, i64>,
    req_idx_a: PyReadonlyArray1<'py, i64>,
    mid_pos_b: PyReadonlyArray3<'py, f64>,
    unit_nrm_b: PyReadonlyArray3<'py, f64>,
    pred_b: PyReadonlyArray3<'py, f64>,
    valid_sup_3d_b: PyReadonlyArray3<'py, bool>,
    sup_2d_b: PyReadonlyArray2<'py, bool>,
    depths_b: PyReadonlyArray1<'py, f64>,
    db_idx: PyReadonlyArray1<'py, i64>,
    req_idx_b: PyReadonlyArray1<'py, i64>,
    common_mask_a: PyReadonlyArray2<'py, bool>,
    vol_nz: i64,
    vol_ny: i64,
    vol_nx: i64,
    du: i64,
    dv: i64,
    pitch_um: f64,
    required_stack_half_vx: i64,
    tie_atol: f64,
    min_exclusive_support_frac: f64,
    window_spec: &str,
    cb_a: Option<PyReadonlyArray2<'py, f64>>,
    cb_b: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mpa = mid_pos_a.as_array();
    let una = unit_nrm_a.as_array();
    let pra = pred_a.as_array();
    let vsa = valid_sup_3d_a.as_array();
    let s2a = sup_2d_a.as_array();
    let dep_a = depths_a.as_array();
    let idx_a = da_idx.as_array();
    let r_idx_a = req_idx_a.as_array();

    let mpb = mid_pos_b.as_array();
    let unb = unit_nrm_b.as_array();
    let prb = pred_b.as_array();
    let vsb = valid_sup_3d_b.as_array();
    let s2b = sup_2d_b.as_array();
    let dep_b = depths_b.as_array();
    let idx_b = db_idx.as_array();
    let r_idx_b = req_idx_b.as_array();

    let cma = common_mask_a.as_array();

    let (ha, wa, da_len) = (pra.shape()[0], pra.shape()[1], pra.shape()[2]);
    let (hb, wb, db_len) = (prb.shape()[0], prb.shape()[1], prb.shape()[2]);
    if mpa.shape() != [ha, wa, 3]
        || una.shape() != [ha, wa, 3]
        || vsa.shape() != [ha, wa, da_len]
        || s2a.shape() != [ha, wa]
        || cma.shape() != [ha, wa]
        || mpb.shape() != [hb, wb, 3]
        || unb.shape() != [hb, wb, 3]
        || vsb.shape() != [hb, wb, db_len]
        || s2b.shape() != [hb, wb]
    {
        return Err(PyValueError::new_err(
            "Mismatched array shapes in b3_max_contributor_attribution_f64",
        ));
    }

    let mpa_own: Vec<f64>;
    let mpa_s = match mpa.as_slice() { Some(s) => s, None => { mpa_own = mpa.iter().copied().collect(); &mpa_own } };
    let una_own: Vec<f64>;
    let una_s = match una.as_slice() { Some(s) => s, None => { una_own = una.iter().copied().collect(); &una_own } };
    let pra_own: Vec<f64>;
    let pra_s = match pra.as_slice() { Some(s) => s, None => { pra_own = pra.iter().copied().collect(); &pra_own } };
    let vsa_own: Vec<bool>;
    let vsa_s = match vsa.as_slice() { Some(s) => s, None => { vsa_own = vsa.iter().copied().collect(); &vsa_own } };
    let s2a_own: Vec<bool>;
    let s2a_s = match s2a.as_slice() { Some(s) => s, None => { s2a_own = s2a.iter().copied().collect(); &s2a_own } };
    let dep_a_v: Vec<f64> = dep_a.iter().copied().collect();
    let idx_a_v: Vec<usize> = idx_a.iter().map(|&k| k as usize).collect();
    let req_a_v: Vec<usize> = r_idx_a.iter().map(|&k| k as usize).collect();

    let mpb_own: Vec<f64>;
    let mpb_s = match mpb.as_slice() { Some(s) => s, None => { mpb_own = mpb.iter().copied().collect(); &mpb_own } };
    let unb_own: Vec<f64>;
    let unb_s = match unb.as_slice() { Some(s) => s, None => { unb_own = unb.iter().copied().collect(); &unb_own } };
    let prb_own: Vec<f64>;
    let prb_s = match prb.as_slice() { Some(s) => s, None => { prb_own = prb.iter().copied().collect(); &prb_own } };
    let vsb_own: Vec<bool>;
    let vsb_s = match vsb.as_slice() { Some(s) => s, None => { vsb_own = vsb.iter().copied().collect(); &vsb_own } };
    let s2b_own: Vec<bool>;
    let s2b_s = match s2b.as_slice() { Some(s) => s, None => { s2b_own = s2b.iter().copied().collect(); &s2b_own } };
    let dep_b_v: Vec<f64> = dep_b.iter().copied().collect();
    let idx_b_v: Vec<usize> = idx_b.iter().map(|&k| k as usize).collect();
    let req_b_v: Vec<usize> = r_idx_b.iter().map(|&k| k as usize).collect();

    let cma_own: Vec<bool>;
    let cma_s = match cma.as_slice() { Some(s) => s, None => { cma_own = cma.iter().copied().collect(); &cma_own } };

    let cba_v: Option<Vec<f64>> = cb_a.map(|arr| {
        let a = arr.as_array();
        a.iter().copied().collect()
    });
    let cbb_v: Option<Vec<f64>> = cb_b.map(|arr| {
        let a = arr.as_array();
        a.iter().copied().collect()
    });

    struct RowAccum {
        n_requested: usize,
        n_common_supported: usize,
        n_ties_a: usize,
        n_ties_b: usize,
        mass_a_shared: f64,
        mass_b_shared: f64,
        sym_num: f64,
        sym_den: f64,
        pot_a_shared: f64,
        pot_b_shared: f64,
        pot_sym_num: f64,
        pot_sym_den: f64,
        ctx_a_shared: f64,
        ctx_b_shared: f64,
        ctx_sym_num: f64,
        ctx_sym_den: f64,
        win_ids_a: Vec<i64>,
        win_ids_b: Vec<i64>,
        all_max_a: Vec<f64>,
        all_max_b: Vec<f64>,
        excl_max_a: Vec<f64>,
        excl_max_b: Vec<f64>,
        prox_dists_um: Vec<f64>,
        argmax_depths_a_vx: Vec<f64>,
        argmax_depths_b_vx: Vec<f64>,
    }

    struct B3Success {
        n_requested: usize,
        n_common_supported: usize,
        stack_support_frac: f64,
        prox_45: f64,
        med_sep: f64,
        pot_ab: f64,
        pot_ba: f64,
        pot_sym: f64,
        ctx_ab: f64,
        ctx_ba: f64,
        ctx_sym: f64,
        mc_ab: f64,
        mc_ba: f64,
        mc_sym: f64,
        win_unique_a: usize,
        win_unique_b: usize,
        win_shared_ab: usize,
        win_jaccard: f64,
        win_cheb1_a_frac: f64,
        n_ties_a: usize,
        n_ties_b: usize,
        med_arg_a: f64,
        med_arg_b: f64,
        ex_frac_a: f64,
        ex_frac_b: f64,
        ex_joint_frac: f64,
        n_ex_joint: usize,
        abstain: bool,
        r_all: Option<f64>,
        r_excl: Option<f64>,
        r_all_matched: Option<f64>,
        delta_r: Option<f64>,
        delta_r_matched: Option<f64>,
        mean_all_a: f64,
        mean_all_b: f64,
        mean_ex_a: Option<f64>,
        mean_ex_b: Option<f64>,
        p95_all_a: f64,
        p95_all_b: f64,
        p95_ex_a: Option<f64>,
        p95_ex_b: Option<f64>,
    }

    let computed = py.detach(|| {
        let row_results: Vec<RowAccum> = (0..ha)
            .into_par_iter()
            .map(|u| {
                let mut acc = RowAccum {
                    n_requested: 0,
                    n_common_supported: 0,
                    n_ties_a: 0,
                    n_ties_b: 0,
                    mass_a_shared: 0.0,
                    mass_b_shared: 0.0,
                    sym_num: 0.0,
                    sym_den: 0.0,
                    pot_a_shared: 0.0,
                    pot_b_shared: 0.0,
                    pot_sym_num: 0.0,
                    pot_sym_den: 0.0,
                    ctx_a_shared: 0.0,
                    ctx_b_shared: 0.0,
                    ctx_sym_num: 0.0,
                    ctx_sym_den: 0.0,
                    win_ids_a: Vec::new(),
                    win_ids_b: Vec::new(),
                    all_max_a: Vec::new(),
                    all_max_b: Vec::new(),
                    excl_max_a: Vec::new(),
                    excl_max_b: Vec::new(),
                    prox_dists_um: Vec::new(),
                    argmax_depths_a_vx: Vec::new(),
                    argmax_depths_b_vx: Vec::new(),
                };

                // Reused per-row scratch buffers (zero heap allocation inside column loop!)
                let mut depth_a_buf: Vec<(usize, f64, [(i64, f64); 8], usize)> =
                    Vec::with_capacity(idx_a_v.len());
                let mut depth_b_buf: Vec<(usize, f64, [(i64, f64); 8], usize)> =
                    Vec::with_capacity(idx_b_v.len());
                let mut pot_a: Vec<(i64, f64)> = Vec::with_capacity(idx_a_v.len() * 8);
                let mut pot_b: Vec<(i64, f64)> = Vec::with_capacity(idx_b_v.len() * 8);
                let mut ctx_a: Vec<(i64, f64)> = Vec::with_capacity(req_a_v.len() * 8);
                let mut ctx_b: Vec<(i64, f64)> = Vec::with_capacity(req_b_v.len() * 8);
                let mut mc_a: Vec<(i64, f64)> = Vec::with_capacity(idx_a_v.len() * 8);
                let mut mc_b: Vec<(i64, f64)> = Vec::with_capacity(idx_b_v.len() * 8);

                let ub_i = (u as i64) + du;
                let row_a_off = u * wa;

                for v in 0..wa {
                    let idx_a2 = row_a_off + v;
                    if !cma_s[idx_a2] {
                        continue;
                    }
                    acc.n_requested += 1;

                    let vb_i = (v as i64) + dv;
                    if ub_i < 0 || ub_i >= (hb as i64) || vb_i < 0 || vb_i >= (wb as i64) {
                        continue;
                    }
                    let ub = ub_i as usize;
                    let vb = vb_i as usize;
                    let idx_b2 = ub * wb + vb;

                    if !(s2a_s[idx_a2] && s2b_s[idx_b2]) {
                        continue;
                    }

                    let cb_av = match &cba_v {
                        Some(vec) => vec[idx_a2],
                        None => 1.0,
                    };
                    let cb_bv = match &cbb_v {
                        Some(vec) => vec[idx_b2],
                        None => 1.0,
                    };
                    if cb_av <= 1e-12 || cb_bv <= 1e-12 {
                        continue;
                    }

                    let a3 = idx_a2 * 3;
                    let b3 = idx_b2 * 3;
                    let (paz, pay, pax) = (mpa_s[a3], mpa_s[a3 + 1], mpa_s[a3 + 2]);
                    let (naz, nay, nax) = (una_s[a3], una_s[a3 + 1], una_s[a3 + 2]);
                    let (pbz, pby, pbx) = (mpb_s[b3], mpb_s[b3 + 1], mpb_s[b3 + 2]);
                    let (nbz, nby, nbx) = (unb_s[b3], unb_s[b3 + 1], unb_s[b3 + 2]);

                    let dn = ((pbz - paz) * naz + (pby - pay) * nay + (pbx - pax) * nax).abs() * pitch_um;
                    acc.prox_dists_um.push(dn);

                    depth_a_buf.clear();
                    let a_d0 = idx_a2 * da_len;
                    for &k in &idx_a_v {
                        let val = pra_s[a_d0 + k];
                        if vsa_s[a_d0 + k] && val.is_finite() {
                            let d_off = dep_a_v[k];
                            let mut corners = [(0i64, 0.0f64); 8];
                            let n_c = trilinear_source_contribs_bounded(
                                paz + d_off * naz,
                                pay + d_off * nay,
                                pax + d_off * nax,
                                vol_nz,
                                vol_ny,
                                vol_nx,
                                cb_av,
                                &mut corners,
                            );
                            if n_c > 0 {
                                depth_a_buf.push((k, val, corners, n_c));
                            }
                        }
                    }

                    depth_b_buf.clear();
                    let b_d0 = idx_b2 * db_len;
                    for &k in &idx_b_v {
                        let val = prb_s[b_d0 + k];
                        if vsb_s[b_d0 + k] && val.is_finite() {
                            let d_off = dep_b_v[k];
                            let mut corners = [(0i64, 0.0f64); 8];
                            let n_c = trilinear_source_contribs_bounded(
                                pbz + d_off * nbz,
                                pby + d_off * nby,
                                pbx + d_off * nbx,
                                vol_nz,
                                vol_ny,
                                vol_nx,
                                cb_bv,
                                &mut corners,
                            );
                            if n_c > 0 {
                                depth_b_buf.push((k, val, corners, n_c));
                            }
                        }
                    }

                    if depth_a_buf.is_empty() || depth_b_buf.is_empty() {
                        continue;
                    }
                    acc.n_common_supported += 1;

                    // Separate +/-required_stack_half_vx input-stack context support proxy
                    ctx_a.clear();
                    for &k in &req_a_v {
                        let val = pra_s[a_d0 + k];
                        if vsa_s[a_d0 + k] && val.is_finite() {
                            let d_off = dep_a_v[k];
                            let mut corners = [(0i64, 0.0f64); 8];
                            let n_c = trilinear_source_contribs_bounded(
                                paz + d_off * naz,
                                pay + d_off * nay,
                                pax + d_off * nax,
                                vol_nz,
                                vol_ny,
                                vol_nx,
                                cb_av,
                                &mut corners,
                            );
                            if n_c > 0 {
                                ctx_a.extend_from_slice(&corners[..n_c]);
                            }
                        }
                    }
                    ctx_b.clear();
                    for &k in &req_b_v {
                        let val = prb_s[b_d0 + k];
                        if vsb_s[b_d0 + k] && val.is_finite() {
                            let d_off = dep_b_v[k];
                            let mut corners = [(0i64, 0.0f64); 8];
                            let n_c = trilinear_source_contribs_bounded(
                                pbz + d_off * nbz,
                                pby + d_off * nby,
                                pbx + d_off * nbx,
                                vol_nz,
                                vol_ny,
                                vol_nx,
                                cb_bv,
                                &mut corners,
                            );
                            if n_c > 0 {
                                ctx_b.extend_from_slice(&corners[..n_c]);
                            }
                        }
                    }
                    let ca_sum = sort_coalesce_normalize(&mut ctx_a, true);
                    let cb_sum = sort_coalesce_normalize(&mut ctx_b, true);
                    if ca_sum > 0.0 && cb_sum > 0.0 {
                        let (ca_sh, cb_sh, c_sn, c_sd) = sorted_weighted_overlap(&ctx_a, &ctx_b);
                        acc.ctx_a_shared += ca_sh;
                        acc.ctx_b_shared += cb_sh;
                        acc.ctx_sym_num += c_sn;
                        acc.ctx_sym_den += c_sd;
                    }

                    // Potential stencil overlap
                    pot_a.clear();
                    for &(_, _, ref corners, n_c) in &depth_a_buf {
                        pot_a.extend_from_slice(&corners[..n_c]);
                    }
                    pot_b.clear();
                    for &(_, _, ref corners, n_c) in &depth_b_buf {
                        pot_b.extend_from_slice(&corners[..n_c]);
                    }
                    sort_coalesce_normalize(&mut pot_a, true);
                    sort_coalesce_normalize(&mut pot_b, true);
                    let (pa_sh, pb_sh, p_sn, p_sd) = sorted_weighted_overlap(&pot_a, &pot_b);
                    acc.pot_a_shared += pa_sh;
                    acc.pot_b_shared += pb_sh;
                    acc.pot_sym_num += p_sn;
                    acc.pot_sym_den += p_sd;

                    // Actual max-contributors with explicit tie handling
                    let mut max_va = f64::NEG_INFINITY;
                    for &(_, val, _, _) in &depth_a_buf {
                        if val > max_va {
                            max_va = val;
                        }
                    }
                    let mut n_ta = 0usize;
                    let mut sum_dep_a = 0.0f64;
                    for &(k, val, _, _) in &depth_a_buf {
                        if (val - max_va).abs() <= tie_atol {
                            n_ta += 1;
                            sum_dep_a += dep_a_v[k];
                        }
                    }
                    if n_ta > 1 {
                        acc.n_ties_a += 1;
                    }
                    acc.argmax_depths_a_vx.push(sum_dep_a / (n_ta as f64));

                    let mut max_vb = f64::NEG_INFINITY;
                    for &(_, val, _, _) in &depth_b_buf {
                        if val > max_vb {
                            max_vb = val;
                        }
                    }
                    let mut n_tb = 0usize;
                    let mut sum_dep_b = 0.0f64;
                    for &(k, val, _, _) in &depth_b_buf {
                        if (val - max_vb).abs() <= tie_atol {
                            n_tb += 1;
                            sum_dep_b += dep_b_v[k];
                        }
                    }
                    if n_tb > 1 {
                        acc.n_ties_b += 1;
                    }
                    acc.argmax_depths_b_vx.push(sum_dep_b / (n_tb as f64));

                    mc_a.clear();
                    let inv_nta = 1.0 / (n_ta as f64);
                    for &(_, val, ref corners, n_c) in &depth_a_buf {
                        if (val - max_va).abs() <= tie_atol {
                            let dsum: f64 = corners[..n_c].iter().map(|e| e.1).sum();
                            let scale = inv_nta / dsum;
                            for &(vid, wv) in &corners[..n_c] {
                                mc_a.push((vid, wv * scale));
                            }
                        }
                    }
                    sort_coalesce_normalize(&mut mc_a, false);
                    for &(vid, _) in &mc_a {
                        acc.win_ids_a.push(vid);
                    }

                    mc_b.clear();
                    let inv_ntb = 1.0 / (n_tb as f64);
                    for &(_, val, ref corners, n_c) in &depth_b_buf {
                        if (val - max_vb).abs() <= tie_atol {
                            let dsum: f64 = corners[..n_c].iter().map(|e| e.1).sum();
                            let scale = inv_ntb / dsum;
                            for &(vid, wv) in &corners[..n_c] {
                                mc_b.push((vid, wv * scale));
                            }
                        }
                    }
                    sort_coalesce_normalize(&mut mc_b, false);
                    for &(vid, _) in &mc_b {
                        acc.win_ids_b.push(vid);
                    }

                    let (ma_sh, mb_sh, m_sn, m_sd) = sorted_weighted_overlap(&mc_a, &mc_b);
                    acc.mass_a_shared += ma_sh;
                    acc.mass_b_shared += mb_sh;
                    acc.sym_num += m_sn;
                    acc.sym_den += m_sd;

                    acc.all_max_a.push(max_va);
                    acc.all_max_b.push(max_vb);

                    // Exclusive-source thin-shell max (disjoint from other surface's potential stencil)
                    let mut ex_a = f64::NEG_INFINITY;
                    let mut has_ex_a = false;
                    for &(_, val, ref corners, n_c) in &depth_a_buf {
                        let disjoint = corners[..n_c]
                            .iter()
                            .all(|&(vid, _)| pot_b.binary_search_by_key(&vid, |e| e.0).is_err());
                        if disjoint && (!has_ex_a || val > ex_a) {
                            ex_a = val;
                            has_ex_a = true;
                        }
                    }
                    acc.excl_max_a.push(if has_ex_a { ex_a } else { f64::NAN });

                    let mut ex_b = f64::NEG_INFINITY;
                    let mut has_ex_b = false;
                    for &(_, val, ref corners, n_c) in &depth_b_buf {
                        let disjoint = corners[..n_c]
                            .iter()
                            .all(|&(vid, _)| pot_a.binary_search_by_key(&vid, |e| e.0).is_err());
                        if disjoint && (!has_ex_b || val > ex_b) {
                            ex_b = val;
                            has_ex_b = true;
                        }
                    }
                    acc.excl_max_b.push(if has_ex_b { ex_b } else { f64::NAN });
                }

                acc.win_ids_a.sort_unstable();
                acc.win_ids_a.dedup();
                acc.win_ids_b.sort_unstable();
                acc.win_ids_b.dedup();
                acc
            })
            .collect();

        // Deterministic row-order merge
        let mut n_requested = 0usize;
        let mut n_common_supported = 0usize;
        let mut n_ties_a = 0usize;
        let mut n_ties_b = 0usize;
        let mut mass_a_shared = 0.0f64;
        let mut mass_b_shared = 0.0f64;
        let mut sym_num = 0.0f64;
        let mut sym_den = 0.0f64;
        let mut pot_a_shared = 0.0f64;
        let mut pot_b_shared = 0.0f64;
        let mut pot_sym_num = 0.0f64;
        let mut pot_sym_den = 0.0f64;
        let mut ctx_a_shared = 0.0f64;
        let mut ctx_b_shared = 0.0f64;
        let mut ctx_sym_num = 0.0f64;
        let mut ctx_sym_den = 0.0f64;

        for r in &row_results {
            n_requested += r.n_requested;
            n_common_supported += r.n_common_supported;
            n_ties_a += r.n_ties_a;
            n_ties_b += r.n_ties_b;
            mass_a_shared += r.mass_a_shared;
            mass_b_shared += r.mass_b_shared;
            sym_num += r.sym_num;
            sym_den += r.sym_den;
            pot_a_shared += r.pot_a_shared;
            pot_b_shared += r.pot_b_shared;
            pot_sym_num += r.pot_sym_num;
            pot_sym_den += r.pot_sym_den;
            ctx_a_shared += r.ctx_a_shared;
            ctx_b_shared += r.ctx_b_shared;
            ctx_sym_num += r.ctx_sym_num;
            ctx_sym_den += r.ctx_sym_den;
        }

        let stack_support_frac = (n_common_supported as f64) / (n_requested.max(1) as f64);
        if n_common_supported == 0 || stack_support_frac < 0.50 {
            return Err((n_requested, n_common_supported, stack_support_frac));
        }

        let mut all_max_a = Vec::with_capacity(n_common_supported);
        let mut all_max_b = Vec::with_capacity(n_common_supported);
        let mut excl_max_a = Vec::with_capacity(n_common_supported);
        let mut excl_max_b = Vec::with_capacity(n_common_supported);
        let mut prox_dists_um = Vec::with_capacity(n_common_supported);
        let mut argmax_a = Vec::with_capacity(n_common_supported);
        let mut argmax_b = Vec::with_capacity(n_common_supported);
        let mut win_a_chunks = Vec::with_capacity(row_results.len());
        let mut win_b_chunks = Vec::with_capacity(row_results.len());

        for mut r in row_results {
            all_max_a.append(&mut r.all_max_a);
            all_max_b.append(&mut r.all_max_b);
            excl_max_a.append(&mut r.excl_max_a);
            excl_max_b.append(&mut r.excl_max_b);
            prox_dists_um.append(&mut r.prox_dists_um);
            argmax_a.append(&mut r.argmax_depths_a_vx);
            argmax_b.append(&mut r.argmax_depths_b_vx);
            win_a_chunks.push(r.win_ids_a);
            win_b_chunks.push(r.win_ids_b);
        }

        let win_a = merge_dedup_chunks(win_a_chunks);
        let win_b = merge_dedup_chunks(win_b_chunks);
        let win_shared_ab = sorted_intersection_len(&win_a, &win_b);
        let win_union_ab = win_a.len() + win_b.len() - win_shared_ab;
        let win_jaccard = (win_shared_ab as f64) / (win_union_ab.max(1) as f64);
        let win_cheb1_a_frac = if !win_a.is_empty() && !win_b.is_empty() {
            let ny_nx = vol_ny * vol_nx;
            let n_cheb1: usize = win_a
                .par_iter()
                .filter(|&&vid| {
                    let iz = vid / ny_nx;
                    let rem = vid % ny_nx;
                    let iy = rem / vol_nx;
                    let ix = rem % vol_nx;
                    for dz in -1i64..=1 {
                        let z2 = iz + dz;
                        if z2 < 0 || z2 >= vol_nz {
                            continue;
                        }
                        let zb = z2 * ny_nx;
                        for dy in -1i64..=1 {
                            let y2 = iy + dy;
                            if y2 < 0 || y2 >= vol_ny {
                                continue;
                            }
                            let yb = zb + y2 * vol_nx;
                            for dx in -1i64..=1 {
                                let x2 = ix + dx;
                                if x2 >= 0
                                    && x2 < vol_nx
                                    && win_b.binary_search(&(yb + x2)).is_ok()
                                {
                                    return true;
                                }
                            }
                        }
                    }
                    false
                })
                .count();
            (n_cheb1 as f64) / (win_a.len() as f64)
        } else {
            0.0
        };

        let mass_total = n_common_supported as f64;
        let prox_45 = (prox_dists_um.iter().filter(|&&d| d <= 45.0).count() as f64)
            / (prox_dists_um.len().max(1) as f64);
        let med_sep = exact_median_f64(&mut prox_dists_um);
        let med_arg_a = exact_median_f64(&mut argmax_a);
        let med_arg_b = exact_median_f64(&mut argmax_b);

        let mut n_ex_a = 0usize;
        let mut n_ex_b = 0usize;
        let mut n_ex_j = 0usize;
        let mut sum_ex_a = 0.0f64;
        let mut sum_ex_b = 0.0f64;
        for (&ea, &eb) in excl_max_a.iter().zip(excl_max_b.iter()) {
            let fa = ea.is_finite();
            let fb = eb.is_finite();
            if fa {
                n_ex_a += 1;
                sum_ex_a += ea;
            }
            if fb {
                n_ex_b += 1;
                sum_ex_b += eb;
            }
            if fa && fb {
                n_ex_j += 1;
            }
        }
        let ex_frac_a = (n_ex_a as f64) / mass_total;
        let ex_frac_b = (n_ex_b as f64) / mass_total;
        let ex_joint_frac = (n_ex_j as f64) / mass_total;

        let r_all = safe_pearson_f64(&all_max_a, &all_max_b);
        let r_excl = if ex_joint_frac >= min_exclusive_support_frac {
            safe_pearson_f64(&excl_max_a, &excl_max_b)
        } else {
            None
        };
        let r_all_matched = if ex_joint_frac >= min_exclusive_support_frac {
            let mut ma = Vec::with_capacity(n_ex_j);
            let mut mb = Vec::with_capacity(n_ex_j);
            for ((&aa, &ab), (&ea, &eb)) in all_max_a
                .iter()
                .zip(all_max_b.iter())
                .zip(excl_max_a.iter().zip(excl_max_b.iter()))
            {
                if ea.is_finite() && eb.is_finite() {
                    ma.push(aa);
                    mb.push(ab);
                }
            }
            safe_pearson_f64(&ma, &mb)
        } else {
            None
        };
        let delta_r = match (r_all, r_excl) {
            (Some(a), Some(b)) => Some(a - b),
            _ => None,
        };
        let delta_r_matched = match (r_all_matched, r_excl) {
            (Some(a), Some(b)) => Some(a - b),
            _ => None,
        };

        let mc_sym_val = sym_num / sym_den.max(1e-12);
        let mean_all_a = all_max_a.iter().sum::<f64>() / mass_total;
        let mean_all_b = all_max_b.iter().sum::<f64>() / mass_total;
        let mean_ex_a = if n_ex_a > 0 { Some(sum_ex_a / (n_ex_a as f64)) } else { None };
        let mean_ex_b = if n_ex_b > 0 { Some(sum_ex_b / (n_ex_b as f64)) } else { None };
        let p95_all_a = exact_linear_percentile_f64(&all_max_a, 95.0).unwrap_or(0.0);
        let p95_all_b = exact_linear_percentile_f64(&all_max_b, 95.0).unwrap_or(0.0);
        let p95_ex_a = exact_linear_percentile_f64(&excl_max_a, 95.0);
        let p95_ex_b = exact_linear_percentile_f64(&excl_max_b, 95.0);

        let geom_depleted =
            ex_frac_a < min_exclusive_support_frac || ex_frac_b < min_exclusive_support_frac;
        let signal_depleted = mc_sym_val >= 0.45
            && mean_all_a.max(mean_all_b) >= 0.16
            && mean_ex_a.map_or(true, |v| v < 0.16)
            && mean_ex_b.map_or(true, |v| v < 0.16);
        let abstain = geom_depleted || signal_depleted;

        Ok(B3Success {
            n_requested,
            n_common_supported,
            stack_support_frac,
            prox_45,
            med_sep,
            pot_ab: pot_a_shared / mass_total,
            pot_ba: pot_b_shared / mass_total,
            pot_sym: pot_sym_num / pot_sym_den.max(1e-12),
            ctx_ab: ctx_a_shared / mass_total,
            ctx_ba: ctx_b_shared / mass_total,
            ctx_sym: ctx_sym_num / ctx_sym_den.max(1e-12),
            mc_ab: mass_a_shared / mass_total,
            mc_ba: mass_b_shared / mass_total,
            mc_sym: mc_sym_val,
            win_unique_a: win_a.len(),
            win_unique_b: win_b.len(),
            win_shared_ab,
            win_jaccard,
            win_cheb1_a_frac,
            n_ties_a,
            n_ties_b,
            med_arg_a,
            med_arg_b,
            ex_frac_a,
            ex_frac_b,
            ex_joint_frac,
            n_ex_joint: n_ex_j,
            abstain,
            r_all,
            r_excl,
            r_all_matched,
            delta_r,
            delta_r_matched,
            mean_all_a,
            mean_all_b,
            mean_ex_a,
            mean_ex_b,
            p95_all_a,
            p95_all_b,
            p95_ex_a,
            p95_ex_b,
        })
    });

    let dict = PyDict::new(py);
    match computed {
        Err((n_requested, n_common_supported, stack_support_frac)) => {
            dict.set_item("method", "B3-2_max_contributor_attribution")?;
            dict.set_item("common_requested_pixels", n_requested)?;
            dict.set_item("common_supported_pixels", n_common_supported)?;
            dict.set_item("stack_support_fraction", stack_support_frac)?;
            dict.set_item("required_stack_half_vx", required_stack_half_vx)?;
            dict.set_item("insufficient_stack_support", true)?;
            dict.set_item("abstain_no_exclusive_evidence", true)?;
            dict.set_item("geometric_proximity_45um_frac", py.None())?;
            let pot_d = PyDict::new(py);
            pot_d.set_item("a_to_b", py.None())?;
            pot_d.set_item("b_to_a", py.None())?;
            pot_d.set_item("symmetric", py.None())?;
            dict.set_item("potential_stencil_overlap", pot_d)?;
            let ctx_d = PyDict::new(py);
            ctx_d.set_item("a_to_b", py.None())?;
            ctx_d.set_item("b_to_a", py.None())?;
            ctx_d.set_item("symmetric", py.None())?;
            dict.set_item("pm8_context_stencil_overlap", ctx_d)?;
            let mc_d = PyDict::new(py);
            mc_d.set_item("a_to_b", py.None())?;
            mc_d.set_item("b_to_a", py.None())?;
            mc_d.set_item("symmetric", py.None())?;
            dict.set_item("max_contributor_overlap", mc_d)?;
            let win_d = PyDict::new(py);
            win_d.set_item("unique_a", 0usize)?;
            win_d.set_item("unique_b", 0usize)?;
            win_d.set_item("shared_ab", 0usize)?;
            win_d.set_item("jaccard", py.None())?;
            win_d.set_item("neighboring_cheb1_a_frac", py.None())?;
            dict.set_item("component_winning_voxels", win_d)?;
            dict.set_item("exclusive_support_fraction_a", 0.0f64)?;
            dict.set_item("exclusive_support_fraction_b", 0.0f64)?;
            dict.set_item("matched_exclusive_joint_pixels", 0usize)?;
            dict.set_item("pred_corr_all_sources", py.None())?;
            dict.set_item("pred_corr_exclusive_sources", py.None())?;
            dict.set_item("pred_corr_all_on_matched_exclusive", py.None())?;
            dict.set_item("pred_corr_drop_on_exclusive", py.None())?;
            dict.set_item("pred_corr_drop_matched", py.None())?;
            dict.set_item("mean_pred_a_exclusive", py.None())?;
            dict.set_item("mean_pred_b_exclusive", py.None())?;
            dict.set_item("p95_pred_a_all", py.None())?;
            dict.set_item("p95_pred_b_all", py.None())?;
            dict.set_item("p95_pred_a_exclusive", py.None())?;
            dict.set_item("p95_pred_b_exclusive", py.None())?;
        }
        Ok(s) => {
            dict.set_item("method", "B3-2_max_contributor_attribution")?;
            dict.set_item("window_spec", window_spec)?;
            dict.set_item("pitch_um", pitch_um)?;
            dict.set_item("common_requested_pixels", s.n_requested)?;
            dict.set_item("common_supported_pixels", s.n_common_supported)?;
            dict.set_item("stack_support_fraction", round_ties_even_dec(s.stack_support_frac, 6))?;
            dict.set_item("required_stack_half_vx", required_stack_half_vx)?;
            dict.set_item("insufficient_stack_support", false)?;
            dict.set_item("geometric_proximity_45um_frac", round_ties_even_dec(s.prox_45, 6))?;
            dict.set_item("median_separation_um", round_ties_even_dec(s.med_sep, 4))?;

            let pot_d = PyDict::new(py);
            pot_d.set_item("a_to_b", round_ties_even_dec(s.pot_ab, 6))?;
            pot_d.set_item("b_to_a", round_ties_even_dec(s.pot_ba, 6))?;
            pot_d.set_item("symmetric", round_ties_even_dec(s.pot_sym, 6))?;
            dict.set_item("potential_stencil_overlap", pot_d)?;

            let ctx_d = PyDict::new(py);
            ctx_d.set_item("a_to_b", round_ties_even_dec(s.ctx_ab, 6))?;
            ctx_d.set_item("b_to_a", round_ties_even_dec(s.ctx_ba, 6))?;
            ctx_d.set_item("symmetric", round_ties_even_dec(s.ctx_sym, 6))?;
            dict.set_item("pm8_context_stencil_overlap", ctx_d)?;

            let mc_d = PyDict::new(py);
            mc_d.set_item("a_to_b", round_ties_even_dec(s.mc_ab, 6))?;
            mc_d.set_item("b_to_a", round_ties_even_dec(s.mc_ba, 6))?;
            mc_d.set_item("symmetric", round_ties_even_dec(s.mc_sym, 6))?;
            dict.set_item("max_contributor_overlap", mc_d)?;

            let win_d = PyDict::new(py);
            win_d.set_item("unique_a", s.win_unique_a)?;
            win_d.set_item("unique_b", s.win_unique_b)?;
            win_d.set_item("shared_ab", s.win_shared_ab)?;
            win_d.set_item("jaccard", round_ties_even_dec(s.win_jaccard, 6))?;
            win_d.set_item("neighboring_cheb1_a_frac", round_ties_even_dec(s.win_cheb1_a_frac, 6))?;
            dict.set_item("component_winning_voxels", win_d)?;

            let tie_d = PyDict::new(py);
            tie_d.set_item("a", s.n_ties_a)?;
            tie_d.set_item("b", s.n_ties_b)?;
            dict.set_item("tie_counts", tie_d)?;

            let arg_d = PyDict::new(py);
            arg_d.set_item("a", round_ties_even_dec(s.med_arg_a, 3))?;
            arg_d.set_item("b", round_ties_even_dec(s.med_arg_b, 3))?;
            dict.set_item("median_argmax_depth_vx", arg_d)?;

            dict.set_item("exclusive_support_fraction_a", round_ties_even_dec(s.ex_frac_a, 6))?;
            dict.set_item("exclusive_support_fraction_b", round_ties_even_dec(s.ex_frac_b, 6))?;
            dict.set_item("exclusive_joint_fraction", round_ties_even_dec(s.ex_joint_frac, 6))?;
            dict.set_item("matched_exclusive_joint_pixels", s.n_ex_joint)?;
            dict.set_item("abstain_no_exclusive_evidence", s.abstain)?;

            match s.r_all {
                Some(v) => dict.set_item("pred_corr_all_sources", round_ties_even_dec(v, 6))?,
                None => dict.set_item("pred_corr_all_sources", py.None())?,
            }
            match s.r_excl {
                Some(v) => dict.set_item("pred_corr_exclusive_sources", round_ties_even_dec(v, 6))?,
                None => dict.set_item("pred_corr_exclusive_sources", py.None())?,
            }
            match s.r_all_matched {
                Some(v) => dict.set_item("pred_corr_all_on_matched_exclusive", round_ties_even_dec(v, 6))?,
                None => dict.set_item("pred_corr_all_on_matched_exclusive", py.None())?,
            }
            match s.delta_r {
                Some(v) => dict.set_item("pred_corr_drop_on_exclusive", round_ties_even_dec(v, 6))?,
                None => dict.set_item("pred_corr_drop_on_exclusive", py.None())?,
            }
            match s.delta_r_matched {
                Some(v) => dict.set_item("pred_corr_drop_matched", round_ties_even_dec(v, 6))?,
                None => dict.set_item("pred_corr_drop_matched", py.None())?,
            }
            dict.set_item("mean_pred_a_all", round_ties_even_dec(s.mean_all_a, 6))?;
            dict.set_item("mean_pred_b_all", round_ties_even_dec(s.mean_all_b, 6))?;
            match s.mean_ex_a {
                Some(v) => dict.set_item("mean_pred_a_exclusive", round_ties_even_dec(v, 6))?,
                None => dict.set_item("mean_pred_a_exclusive", py.None())?,
            }
            match s.mean_ex_b {
                Some(v) => dict.set_item("mean_pred_b_exclusive", round_ties_even_dec(v, 6))?,
                None => dict.set_item("mean_pred_b_exclusive", py.None())?,
            }
            dict.set_item("p95_pred_a_all", round_ties_even_dec(s.p95_all_a, 6))?;
            dict.set_item("p95_pred_b_all", round_ties_even_dec(s.p95_all_b, 6))?;
            match s.p95_ex_a {
                Some(v) => dict.set_item("p95_pred_a_exclusive", round_ties_even_dec(v, 6))?,
                None => dict.set_item("p95_pred_a_exclusive", py.None())?,
            }
            match s.p95_ex_b {
                Some(v) => dict.set_item("p95_pred_b_exclusive", round_ties_even_dec(v, 6))?,
                None => dict.set_item("p95_pred_b_exclusive", py.None())?,
            }
            dict.set_item("p3d_immutable_verified", true)?;
        }
    }
    Ok(dict)
}

/// Return coordinate-free build metadata for parity and benchmark manifests.
#[pyfunction]
fn build_metadata<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("rust_pkg_version", env!("CARGO_PKG_VERSION"))?;
    dict.set_item("abi3_min_python", "3.12")?;
    dict.set_item("rayon_num_threads", rayon::current_num_threads())?;
    dict.set_item("target_arch", std::env::consts::ARCH)?;
    dict.set_item("target_os", std::env::consts::OS)?;
    Ok(dict)
}

#[pymodule]
fn vesuvius_fast(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pack_trilinear_corners_f64, m)?)?;
    m.add_function(wrap_pyfunction!(
        compute_positive_weight_trilinear_overlap_f64,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(best_integer_lag_ncc_f64, m)?)?;
    m.add_function(wrap_pyfunction!(
        compute_triangulated_sheet_area_and_arc_f64,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(b3_max_contributor_attribution_f64, m)?)?;
    m.add_function(wrap_pyfunction!(build_metadata, m)?)?;
    Ok(())
}
