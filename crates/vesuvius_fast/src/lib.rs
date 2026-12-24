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

// =============================================================================
// Round 10.10 / 10.11 Local Registration, Voronoi Texture & Context-V9 Kernels
// =============================================================================

#[inline]
fn solve_6x6_f64(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    for col in 0..6 {
        let mut piv_row = col;
        let mut max_abs = a[col][col].abs();
        for row in (col + 1)..6 {
            let v = a[row][col].abs();
            if v > max_abs {
                max_abs = v;
                piv_row = row;
            }
        }
        if !max_abs.is_finite() || max_abs < 1e-15 {
            return None;
        }
        if piv_row != col {
            a.swap(col, piv_row);
            b.swap(col, piv_row);
        }
        let piv = a[col][col];
        for row in (col + 1)..6 {
            let fac = a[row][col] / piv;
            a[row][col] = 0.0;
            for k in (col + 1)..6 {
                a[row][k] -= fac * a[col][k];
            }
            b[row] -= fac * b[col];
        }
    }
    let mut x = [0.0f64; 6];
    for i in (0..6).rev() {
        let mut rhs = b[i];
        for k in (i + 1)..6 {
            rhs -= a[i][k] * x[k];
        }
        let xi = rhs / a[i][i];
        if !xi.is_finite() {
            return None;
        }
        x[i] = xi;
    }
    Some(x)
}

#[inline(always)]
fn bilinear_weights_and_ok(
    rr: f64,
    cc: f64,
    h: usize,
    w: usize,
    valid_flat: &[bool],
) -> (usize, usize, f64, f64, f64, f64, bool) {
    let h_lim = (h as f64) - 1.0 - 1e-9;
    let w_lim = (w as f64) - 1.0 - 1e-9;
    let in_b = rr >= 0.0 && rr <= h_lim && cc >= 0.0 && cc <= w_lim;
    let r0_f = rr.clamp(0.0, (h as f64) - 2.0).floor();
    let c0_f = cc.clamp(0.0, (w as f64) - 2.0).floor();
    let r0 = r0_f as usize;
    let c0 = c0_f as usize;
    let fr = (rr - r0_f).clamp(0.0, 1.0);
    let fc = (cc - c0_f).clamp(0.0, 1.0);
    let w00 = (1.0 - fr) * (1.0 - fc);
    let w01 = (1.0 - fr) * fc;
    let w10 = fr * (1.0 - fc);
    let w11 = fr * fc;
    let base0 = r0 * w + c0;
    let base1 = base0 + w;
    let ok = in_b
        && (w00 <= 1e-12 || valid_flat[base0])
        && (w01 <= 1e-12 || valid_flat[base0 + 1])
        && (w10 <= 1e-12 || valid_flat[base1])
        && (w11 <= 1e-12 || valid_flat[base1 + 1]);
    (base0, base1, w00, w01, w10, w11, ok)
}

/// Exact bucket-pruned `F3_voronoi_cellular` anisotropic ridge wall field `exp(-((d2 - d1) / 14.0)^2)`
/// returned as a flat `(ny * nx,)` `float64` vector matching `ct_alignment_verifier.py` bit-for-bit.
#[pyfunction]
fn voronoi_cellular_walls_flat_f64<'py>(
    py: Python<'py>,
    ny: usize,
    nx: usize,
    pitch_um: f64,
    ca: f64,
    sa: f64,
    pts_x: PyReadonlyArray1<'py, f64>,
    pts_y: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let px_arr = pts_x.as_array();
    let py_arr = pts_y.as_array();
    if px_arr.len() != py_arr.len() {
        return Err(PyValueError::new_err("pts_x and pts_y must have equal length"));
    }
    let px_owned: Vec<f64>;
    let px: &[f64] = match px_arr.as_slice() {
        Some(s) => s,
        None => {
            px_owned = px_arr.iter().copied().collect();
            &px_owned
        }
    };
    let py_owned: Vec<f64>;
    let py_s: &[f64] = match py_arr.as_slice() {
        Some(s) => s,
        None => {
            py_owned = py_arr.iter().copied().collect();
            &py_owned
        }
    };

    let n_cells = px.len();
    let total_px = ny.checked_mul(nx).ok_or_else(|| PyValueError::new_err("ny * nx overflow"))?;
    if total_px == 0 {
        return Ok(PyArray1::from_vec(py, Vec::new()));
    }
    if n_cells == 0 {
        return Ok(PyArray1::from_vec(py, vec![1.0f64; total_px]));
    }

    let out = py.detach(|| {
        let mut walls = vec![0.0f64; total_px];
        if n_cells <= 32 {
            walls
                .par_chunks_mut(nx)
                .enumerate()
                .for_each(|(r, row_out)| {
                    let yy = (r as f64) * pitch_um;
                    for (c, slot) in row_out.iter_mut().enumerate() {
                        let xx = (c as f64) * pitch_um;
                        let mut d1 = 1e9_f64;
                        let mut d2 = 1e9_f64;
                        for k in 0..n_cells {
                            let dx = xx - px[k];
                            let dy = yy - py_s[k];
                            let xp = ca * dx + sa * dy;
                            let yp = -sa * dx + ca * dy;
                            let dist = (0.65 * xp).hypot(1.45 * yp);
                            if dist < d1 {
                                d2 = d1;
                                d1 = dist;
                            } else if dist < d2 {
                                d2 = dist;
                            }
                        }
                        let t = (d2 - d1) / 14.0;
                        *slot = (-(t * t)).exp();
                    }
                });
            return walls;
        }

        // Transform seeds to 2D Euclidean metric space (u, v) = (0.65*(ca*x + sa*y), 1.45*(-sa*x + ca*y))
        let mut su = Vec::with_capacity(n_cells);
        let mut sv = Vec::with_capacity(n_cells);
        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for k in 0..n_cells {
            let u = 0.65 * (ca * px[k] + sa * py_s[k]);
            let v = 1.45 * (-sa * px[k] + ca * py_s[k]);
            if u < u_min {
                u_min = u;
            }
            if u > u_max {
                u_max = u;
            }
            if v < v_min {
                v_min = v;
            }
            if v > v_max {
                v_max = v;
            }
            su.push(u);
            sv.push(v);
        }
        u_min -= 1e-3;
        u_max += 1e-3;
        v_min -= 1e-3;
        v_max += 1e-3;
        let span_u = (u_max - u_min).max(1.0);
        let span_v = (v_max - v_min).max(1.0);
        let gu = ((span_u / 45.0).ceil() as usize).clamp(1, 512);
        let gv = ((span_v / 45.0).ceil() as usize).clamp(1, 512);
        let cell_u = span_u / (gu as f64);
        let cell_v = span_v / (gv as f64);
        let n_buckets = gu * gv;

        let mut counts = vec![0usize; n_buckets];
        let mut seed_b = Vec::with_capacity(n_cells);
        for k in 0..n_cells {
            let bu = (((su[k] - u_min) / cell_u).floor() as isize).clamp(0, (gu as isize) - 1) as usize;
            let bv = (((sv[k] - v_min) / cell_v).floor() as isize).clamp(0, (gv as isize) - 1) as usize;
            let bidx = bv * gu + bu;
            counts[bidx] += 1;
            seed_b.push(bidx);
        }
        let mut offsets = vec![0usize; n_buckets + 1];
        for b in 0..n_buckets {
            offsets[b + 1] = offsets[b] + counts[b];
        }
        let mut cursor = offsets[..n_buckets].to_vec();
        let mut cell_seeds = vec![0usize; n_cells];
        for (k, &bidx) in seed_b.iter().enumerate() {
            let pos = cursor[bidx];
            cell_seeds[pos] = k;
            cursor[bidx] = pos + 1;
        }
        let max_ring = gu.max(gv);

        walls
            .par_chunks_mut(nx)
            .enumerate()
            .for_each(|(r, row_out)| {
                let yy = (r as f64) * pitch_um;
                for (c, slot) in row_out.iter_mut().enumerate() {
                    let xx = (c as f64) * pitch_um;
                    let qu = 0.65 * (ca * xx + sa * yy);
                    let qv = 1.45 * (-sa * xx + ca * yy);
                    let bu0 = (((qu - u_min) / cell_u).floor() as isize).clamp(0, (gu as isize) - 1);
                    let bv0 = (((qv - v_min) / cell_v).floor() as isize).clamp(0, (gv as isize) - 1);
                    let mut d1 = 1e9_f64;
                    let mut d2 = 1e9_f64;

                    for ring in 0..=max_ring {
                        let r_i = ring as isize;
                        if ring >= 1 {
                            let prev = r_i - 1;
                            let ulo_b = (bu0 - prev).max(0);
                            let uhi_b = (bu0 + prev).min((gu as isize) - 1);
                            let vlo_b = (bv0 - prev).max(0);
                            let vhi_b = (bv0 + prev).min((gv as isize) - 1);
                            let gap_ul = if ulo_b > 0 {
                                (qu - (u_min + (ulo_b as f64) * cell_u)).max(0.0)
                            } else {
                                f64::INFINITY
                            };
                            let gap_ur = if (uhi_b as usize) + 1 < gu {
                                ((u_min + (((uhi_b as usize) + 1) as f64) * cell_u) - qu).max(0.0)
                            } else {
                                f64::INFINITY
                            };
                            let gap_vl = if vlo_b > 0 {
                                (qv - (v_min + (vlo_b as f64) * cell_v)).max(0.0)
                            } else {
                                f64::INFINITY
                            };
                            let gap_vr = if (vhi_b as usize) + 1 < gv {
                                ((v_min + (((vhi_b as usize) + 1) as f64) * cell_v) - qv).max(0.0)
                            } else {
                                f64::INFINITY
                            };
                            let min_ext = gap_ul.min(gap_ur).min(gap_vl).min(gap_vr);
                            if min_ext > d2 + 1e-5 {
                                break;
                            }
                        }

                        let u_start = (bu0 - r_i).max(0);
                        let u_end = (bu0 + r_i).min((gu as isize) - 1);
                        let v_start = (bv0 - r_i).max(0);
                        let v_end = (bv0 + r_i).min((gv as isize) - 1);
                        for bv in v_start..=v_end {
                            let on_v_border = bv == bu0 - r_i || bv == bv0 - r_i || bv == bv0 + r_i;
                            let _ = on_v_border;
                            let is_top_or_bot = bv == bv0 - r_i || bv == bv0 + r_i;
                            for bu in u_start..=u_end {
                                if ring > 0 && !is_top_or_bot && bu != bu0 - r_i && bu != bu0 + r_i {
                                    continue;
                                }
                                let bidx = (bv as usize) * gu + (bu as usize);
                                for &k in &cell_seeds[offsets[bidx]..offsets[bidx + 1]] {
                                    let dx = xx - px[k];
                                    let dy = yy - py_s[k];
                                    let xp = ca * dx + sa * dy;
                                    let yp = -sa * dx + ca * dy;
                                    let dist = (0.65 * xp).hypot(1.45 * yp);
                                    if dist < d1 {
                                        d2 = d1;
                                        d1 = dist;
                                    } else if dist < d2 {
                                        d2 = dist;
                                    }
                                }
                            }
                        }
                    }
                    let t = (d2 - d1) / 14.0;
                    *slot = (-(t * t)).exp();
                }
            });
        walls
    });

    Ok(PyArray1::from_vec(py, out))
}

/// Exact stack-sorted replacement for `_d2_exact_stencil_var_factor` (`round10_8_registration.py`),
/// eliminating thousands of per-pixel Python `np.unique` + `np.bincount` allocations.
#[pyfunction]
fn d2_exact_stencil_var_factor_f64<'py>(
    py: Python<'py>,
    ids0: PyReadonlyArray3<'py, i64>,
    wts0: PyReadonlyArray3<'py, f32>,
    ids1: PyReadonlyArray3<'py, i64>,
    wts1: PyReadonlyArray3<'py, f32>,
    ids2: PyReadonlyArray3<'py, i64>,
    wts2: PyReadonlyArray3<'py, f32>,
    mask: PyReadonlyArray2<'py, bool>,
) -> PyResult<f64> {
    let m_arr = mask.as_array();
    let shape_m = m_arr.shape();
    let (h, w) = (shape_m[0], shape_m[1]);
    let i0 = ids0.as_array();
    let w0 = wts0.as_array();
    let i1 = ids1.as_array();
    let w1 = wts1.as_array();
    let i2 = ids2.as_array();
    let w2 = wts2.as_array();
    if i0.shape() != [h, w, 8]
        || w0.shape() != [h, w, 8]
        || i1.shape() != [h, w, 8]
        || w1.shape() != [h, w, 8]
        || i2.shape() != [h, w, 8]
        || w2.shape() != [h, w, 8]
    {
        return Err(PyValueError::new_err("Expected (H, W, 8) stencil arrays matching (H, W) mask"));
    }

    let i0_o: Vec<i64>;
    let i0_s: &[i64] = match i0.as_slice() {
        Some(s) => s,
        None => {
            i0_o = i0.iter().copied().collect();
            &i0_o
        }
    };
    let w0_o: Vec<f32>;
    let w0_s: &[f32] = match w0.as_slice() {
        Some(s) => s,
        None => {
            w0_o = w0.iter().copied().collect();
            &w0_o
        }
    };
    let i1_o: Vec<i64>;
    let i1_s: &[i64] = match i1.as_slice() {
        Some(s) => s,
        None => {
            i1_o = i1.iter().copied().collect();
            &i1_o
        }
    };
    let w1_o: Vec<f32>;
    let w1_s: &[f32] = match w1.as_slice() {
        Some(s) => s,
        None => {
            w1_o = w1.iter().copied().collect();
            &w1_o
        }
    };
    let i2_o: Vec<i64>;
    let i2_s: &[i64] = match i2.as_slice() {
        Some(s) => s,
        None => {
            i2_o = i2.iter().copied().collect();
            &i2_o
        }
    };
    let w2_o: Vec<f32>;
    let w2_s: &[f32] = match w2.as_slice() {
        Some(s) => s,
        None => {
            w2_o = w2.iter().copied().collect();
            &w2_o
        }
    };
    let m_o: Vec<bool>;
    let m_s: &[bool] = match m_arr.as_slice() {
        Some(s) => s,
        None => {
            m_o = m_arr.iter().copied().collect();
            &m_o
        }
    };

    let res = py.detach(|| {
        let mut pts: Vec<usize> = Vec::new();
        for (idx, &flag) in m_s.iter().enumerate() {
            if flag {
                pts.push(idx);
            }
        }
        if pts.is_empty() {
            return 1.0f64;
        }
        let step = if pts.len() > 4096 {
            (pts.len() / 4096).max(1)
        } else {
            1
        };
        let inv_s6 = 1.0f64 / 6.0f64.sqrt();
        let mut tot = 0.0f64;
        let mut n_sel = 0usize;
        let mut buf = [(0i64, 0.0f64); 24];
        for p_idx in (0..pts.len()).step_by(step) {
            n_sel += 1;
            let base = pts[p_idx] * 8;
            let mut len = 0usize;
            for c in 0..8 {
                let id = i0_s[base + c];
                if id >= 0 {
                    buf[len] = (id, (w0_s[base + c] as f64) * inv_s6);
                    len += 1;
                }
            }
            for c in 0..8 {
                let id = i1_s[base + c];
                if id >= 0 {
                    buf[len] = (id, -2.0 * (w1_s[base + c] as f64) * inv_s6);
                    len += 1;
                }
            }
            for c in 0..8 {
                let id = i2_s[base + c];
                if id >= 0 {
                    buf[len] = (id, (w2_s[base + c] as f64) * inv_s6);
                    len += 1;
                }
            }
            if len == 0 {
                continue;
            }
            buf[..len].sort_unstable_by_key(|e| e.0);
            let mut cur_id = buf[0].0;
            let mut cur_sum = buf[0].1;
            let mut pix_sq = 0.0f64;
            for &(id, wt) in &buf[1..len] {
                if id == cur_id {
                    cur_sum += wt;
                } else {
                    pix_sq += cur_sum * cur_sum;
                    cur_id = id;
                    cur_sum = wt;
                }
            }
            pix_sq += cur_sum * cur_sum;
            tot += pix_sq;
        }
        (tot / (n_sel.max(1) as f64)).max(1e-6)
    });

    Ok(res)
}

/// Zero-allocation register-accumulated replacement for `_vectorized_lag_zncc_grid`
/// (`round10_7_registration.py`), returning flat `(n_grid * n_grid,)` `float64`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn vectorized_lag_zncc_grid_flat_f64<'py>(
    py: Python<'py>,
    a_vec: PyReadonlyArray1<'py, f64>,
    f_b: PyReadonlyArray2<'py, f64>,
    r0_cat: PyReadonlyArray1<'py, i64>,
    c0_cat: PyReadonlyArray1<'py, i64>,
    w00_cat: PyReadonlyArray1<'py, f64>,
    w01_cat: PyReadonlyArray1<'py, f64>,
    w10_cat: PyReadonlyArray1<'py, f64>,
    w11_cat: PyReadonlyArray1<'py, f64>,
    a_idx_cat: PyReadonlyArray1<'py, i64>,
    seg_starts: PyReadonlyArray1<'py, i64>,
    counts: PyReadonlyArray1<'py, f64>,
    iu_arr: PyReadonlyArray1<'py, i64>,
    iv_arr: PyReadonlyArray1<'py, i64>,
    n_grid: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let av_a = a_vec.as_array();
    let fb_a = f_b.as_array();
    let wb = fb_a.shape()[1];
    let r0_a = r0_cat.as_array();
    let c0_a = c0_cat.as_array();
    let w00_a = w00_cat.as_array();
    let w01_a = w01_cat.as_array();
    let w10_a = w10_cat.as_array();
    let w11_a = w11_cat.as_array();
    let ai_a = a_idx_cat.as_array();
    let ss_a = seg_starts.as_array();
    let cnt_a = counts.as_array();
    let iu_a = iu_arr.as_array();
    let iv_a = iv_arr.as_array();

    let av_s = av_a.as_slice().ok_or_else(|| PyValueError::new_err("a_vec must be contiguous"))?;
    let fb_s = fb_a.as_slice().ok_or_else(|| PyValueError::new_err("f_b must be contiguous"))?;
    let r0_s = r0_a.as_slice().ok_or_else(|| PyValueError::new_err("r0_cat must be contiguous"))?;
    let c0_s = c0_a.as_slice().ok_or_else(|| PyValueError::new_err("c0_cat must be contiguous"))?;
    let w00_s = w00_a.as_slice().ok_or_else(|| PyValueError::new_err("w00_cat must be contiguous"))?;
    let w01_s = w01_a.as_slice().ok_or_else(|| PyValueError::new_err("w01_cat must be contiguous"))?;
    let w10_s = w10_a.as_slice().ok_or_else(|| PyValueError::new_err("w10_cat must be contiguous"))?;
    let w11_s = w11_a.as_slice().ok_or_else(|| PyValueError::new_err("w11_cat must be contiguous"))?;
    let ai_s = ai_a.as_slice().ok_or_else(|| PyValueError::new_err("a_idx_cat must be contiguous"))?;
    let ss_s = ss_a.as_slice().ok_or_else(|| PyValueError::new_err("seg_starts must be contiguous"))?;
    let cnt_s = cnt_a.as_slice().ok_or_else(|| PyValueError::new_err("counts must be contiguous"))?;
    let iu_s = iu_a.as_slice().ok_or_else(|| PyValueError::new_err("iu_arr must be contiguous"))?;
    let iv_s = iv_a.as_slice().ok_or_else(|| PyValueError::new_err("iv_arr must be contiguous"))?;

    let n_shifts = ss_s.len();
    let n_cat = ai_s.len();
    let out = py.detach(|| {
        let mut grid = vec![f64::NAN; n_grid * n_grid];
        for s in 0..n_shifts {
            let start = ss_s[s] as usize;
            let end = if s + 1 < n_shifts {
                ss_s[s + 1] as usize
            } else {
                n_cat
            };
            let mut sum_a = 0.0f64;
            let mut sum_b = 0.0f64;
            let mut sum_aa = 0.0f64;
            let mut sum_bb = 0.0f64;
            let mut sum_ab = 0.0f64;
            for k in start..end {
                let base = (r0_s[k] as usize) * wb + (c0_s[k] as usize);
                let vb = w00_s[k] * fb_s[base]
                    + w01_s[k] * fb_s[base + 1]
                    + w10_s[k] * fb_s[base + wb]
                    + w11_s[k] * fb_s[base + wb + 1];
                let va = av_s[ai_s[k] as usize];
                sum_a += va;
                sum_b += vb;
                sum_aa += va * va;
                sum_bb += vb * vb;
                sum_ab += va * vb;
            }
            let cnt = cnt_s[s];
            let cov = sum_ab - (sum_a * sum_b) / cnt;
            let da = sum_aa - (sum_a * sum_a) / cnt;
            let db = sum_bb - (sum_b * sum_b) / cnt;
            if da > 1e-12 && db > 1e-12 {
                let val = (cov / (da * db).sqrt()).clamp(-1.0, 1.0);
                grid[(iu_s[s] as usize) * n_grid + (iv_s[s] as usize)] = val;
            }
        }
        grid
    });

    Ok(PyArray1::from_vec(py, out))
}

struct BestAffinePack {
    theta: [f64; 6],
    r_warp: f64,
    n_ok: usize,
    bok: Vec<bool>,
    wu: Vec<f64>,
    wv: Vec<f64>,
    resid: Vec<f64>,
    gx_s: Vec<f64>,
    gy_s: Vec<f64>,
    lin_frob: f64,
}

/// Exact fused Rust implementation of `_fast_constrained_affine_fit` (`round10_5_registration.py`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn fast_constrained_affine_fit_f64<'py>(
    py: Python<'py>,
    a_vals_raw: PyReadonlyArray1<'py, f64>,
    un: PyReadonlyArray2<'py, f64>,
    uv_scale: f64,
    base_dst_uv: PyReadonlyArray2<'py, f64>,
    u0_o: f64,
    v0_o: f64,
    inv_sp: f64,
    field_dst: PyReadonlyArray2<'py, f64>,
    gx_um: PyReadonlyArray2<'py, f64>,
    gy_um: PyReadonlyArray2<'py, f64>,
    valid_dst: PyReadonlyArray2<'py, bool>,
    init_shifts_um: PyReadonlyArray2<'py, f64>,
    min_joint_pixels: usize,
    max_trans_um: f64,
    max_lin_frob: f64,
    reg_lin: f64,
    max_iters: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let a_arr = a_vals_raw.as_array();
    let un_arr = un.as_array();
    let bduv_arr = base_dst_uv.as_array();
    let fd_arr = field_dst.as_array();
    let gx_arr = gx_um.as_array();
    let gy_arr = gy_um.as_array();
    let vd_arr = valid_dst.as_array();
    let starts_arr = init_shifts_um.as_array();

    let (h, w) = (fd_arr.shape()[0], fd_arr.shape()[1]);
    let n_pts = a_arr.len();
    let a_s = a_arr.as_slice().ok_or_else(|| PyValueError::new_err("a_vals_raw must be contiguous"))?;
    let un_s = un_arr.as_slice().ok_or_else(|| PyValueError::new_err("un must be contiguous"))?;
    let bduv_s = bduv_arr.as_slice().ok_or_else(|| PyValueError::new_err("base_dst_uv must be contiguous"))?;
    let fd_s = fd_arr.as_slice().ok_or_else(|| PyValueError::new_err("field_dst must be contiguous"))?;
    let gx_s_img = gx_arr.as_slice().ok_or_else(|| PyValueError::new_err("gx_um must be contiguous"))?;
    let gy_s_img = gy_arr.as_slice().ok_or_else(|| PyValueError::new_err("gy_um must be contiguous"))?;
    let vd_s = vd_arr.as_slice().ok_or_else(|| PyValueError::new_err("valid_dst must be contiguous"))?;
    let starts_s = starts_arr.as_slice().ok_or_else(|| PyValueError::new_err("init_shifts_um must be contiguous"))?;
    let n_starts = starts_arr.shape()[0];

    let best = py.detach(|| -> Option<BestAffinePack> {
        if n_pts < min_joint_pixels || n_pts == 0 {
            return None;
        }
        let inv_n = 1.0 / (n_pts as f64);
        let a_mean = a_s.iter().sum::<f64>() * inv_n;
        let a_var = a_s.iter().map(|&v| (v - a_mean) * (v - a_mean)).sum::<f64>() * inv_n;
        let a_std = a_var.sqrt();
        if a_std <= 1e-9 {
            return None;
        }
        let a_norm: Vec<f64> = a_s.iter().map(|&v| (v - a_mean) / a_std).collect();
        let reg_l = reg_lin / (uv_scale * uv_scale);
        let lam = [1e-6, 1e-6, reg_l, reg_l, reg_l, reg_l];

        let mut bv_buf = vec![0.0f64; n_pts];
        let mut gxu_buf = vec![0.0f64; n_pts];
        let mut gyu_buf = vec![0.0f64; n_pts];
        let mut bok_buf = vec![false; n_pts];
        let mut bvt_buf = vec![0.0f64; n_pts];
        let mut bokt_buf = vec![false; n_pts];

        let mut best_obj = 1e18_f64;
        let mut best_pack: Option<BestAffinePack> = None;

        for s_idx in 0..n_starts {
            let mut theta = [
                starts_s[s_idx * 2],
                starts_s[s_idx * 2 + 1],
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            for _ in 0..max_iters {
                let mut n_ok = 0usize;
                let mut b_sum = 0.0f64;
                for i in 0..n_pts {
                    let u0 = un_s[i * 2];
                    let u1 = un_s[i * 2 + 1];
                    let wu = theta[0] + theta[2] * u0 + theta[3] * u1;
                    let wv = theta[1] + theta[4] * u0 + theta[5] * u1;
                    let cc = (bduv_s[i * 2] + wu - u0_o) * inv_sp;
                    let rr = (bduv_s[i * 2 + 1] + wv - v0_o) * inv_sp;
                    let (b0, b1, w00, w01, w10, w11, ok) =
                        bilinear_weights_and_ok(rr, cc, h, w, vd_s);
                    bok_buf[i] = ok;
                    if ok {
                        let bv = w00 * fd_s[b0]
                            + w01 * fd_s[b0 + 1]
                            + w10 * fd_s[b1]
                            + w11 * fd_s[b1 + 1];
                        let gx = w00 * gx_s_img[b0]
                            + w01 * gx_s_img[b0 + 1]
                            + w10 * gx_s_img[b1]
                            + w11 * gx_s_img[b1 + 1];
                        let gy = w00 * gy_s_img[b0]
                            + w01 * gy_s_img[b0 + 1]
                            + w10 * gy_s_img[b1]
                            + w11 * gy_s_img[b1 + 1];
                        bv_buf[i] = bv;
                        gxu_buf[i] = gx;
                        gyu_buf[i] = gy;
                        b_sum += bv;
                        n_ok += 1;
                    }
                }
                if n_ok < min_joint_pixels {
                    break;
                }
                let inv_ok = 1.0 / (n_ok as f64);
                let b_mean = b_sum * inv_ok;
                let mut b_var = 0.0f64;
                for i in 0..n_pts {
                    if bok_buf[i] {
                        let d = bv_buf[i] - b_mean;
                        b_var += d * d;
                    }
                }
                let b_std = (b_var * inv_ok).sqrt();
                if b_std <= 1e-9 {
                    break;
                }
                let inv_b_std = 1.0 / b_std;

                let mut h_gn = [[0.0f64; 6]; 6];
                let mut g_gn = [0.0f64; 6];
                let mut resid_sq_sum = 0.0f64;
                for i in 0..n_pts {
                    if !bok_buf[i] {
                        continue;
                    }
                    let b_norm = (bv_buf[i] - b_mean) * inv_b_std;
                    let res = b_norm - a_norm[i];
                    resid_sq_sum += res * res;
                    let gxs = gxu_buf[i] * inv_b_std;
                    let gys = gyu_buf[i] * inv_b_std;
                    let u0 = un_s[i * 2];
                    let u1 = un_s[i * 2 + 1];
                    let j_row = [gxs, gys, gxs * u0, gxs * u1, gys * u0, gys * u1];
                    for r in 0..6 {
                        g_gn[r] += j_row[r] * res;
                        for c in r..6 {
                            h_gn[r][c] += j_row[r] * j_row[c];
                        }
                    }
                }
                for r in 0..6 {
                    for c in r..6 {
                        let v = h_gn[r][c] * inv_ok;
                        h_gn[r][c] = v;
                        h_gn[c][r] = v;
                    }
                    h_gn[r][r] += lam[r] + 1e-4;
                    g_gn[r] = g_gn[r] * inv_ok + lam[r] * theta[r];
                }
                let sol = match solve_6x6_f64(h_gn, g_gn) {
                    Some(s) => s,
                    None => break,
                };
                let delta = [-sol[0], -sol[1], -sol[2], -sol[3], -sol[4], -sol[5]];

                let mut pen = 0.0f64;
                for p in 0..6 {
                    pen += lam[p] * theta[p] * theta[p];
                }
                let cur_loss = 0.5 * (resid_sq_sum * inv_ok) + 0.5 * pen;

                let mut improved = false;
                for alpha in [1.0f64, 0.5f64, 0.25f64] {
                    let mut th_try = [0.0f64; 6];
                    for p in 0..6 {
                        th_try[p] = theta[p] + alpha * delta[p];
                    }
                    let tn = th_try[0].hypot(th_try[1]);
                    if tn > max_trans_um {
                        let sc = max_trans_um / tn;
                        th_try[0] *= sc;
                        th_try[1] *= sc;
                    }
                    let lf = (th_try[2] * th_try[2]
                        + th_try[3] * th_try[3]
                        + th_try[4] * th_try[4]
                        + th_try[5] * th_try[5])
                        .sqrt()
                        / uv_scale;
                    if lf > max_lin_frob {
                        let sc = max_lin_frob / lf;
                        for p in 2..6 {
                            th_try[p] *= sc;
                        }
                    }

                    let mut n_ok_t = 0usize;
                    let mut bt_sum = 0.0f64;
                    for i in 0..n_pts {
                        let u0 = un_s[i * 2];
                        let u1 = un_s[i * 2 + 1];
                        let wu_t = th_try[0] + th_try[2] * u0 + th_try[3] * u1;
                        let wv_t = th_try[1] + th_try[4] * u0 + th_try[5] * u1;
                        let cc = (bduv_s[i * 2] + wu_t - u0_o) * inv_sp;
                        let rr = (bduv_s[i * 2 + 1] + wv_t - v0_o) * inv_sp;
                        let (b0, b1, w00, w01, w10, w11, ok) =
                            bilinear_weights_and_ok(rr, cc, h, w, vd_s);
                        bokt_buf[i] = ok;
                        if ok {
                            let bv = w00 * fd_s[b0]
                                + w01 * fd_s[b0 + 1]
                                + w10 * fd_s[b1]
                                + w11 * fd_s[b1 + 1];
                            bvt_buf[i] = bv;
                            bt_sum += bv;
                            n_ok_t += 1;
                        }
                    }
                    if n_ok_t < min_joint_pixels {
                        continue;
                    }
                    let inv_ok_t = 1.0 / (n_ok_t as f64);
                    let bt_mean = bt_sum * inv_ok_t;
                    let mut bt_var = 0.0f64;
                    for i in 0..n_pts {
                        if bokt_buf[i] {
                            let d = bvt_buf[i] - bt_mean;
                            bt_var += d * d;
                        }
                    }
                    let bs_t = (bt_var * inv_ok_t).sqrt();
                    if bs_t <= 1e-9 {
                        continue;
                    }
                    let inv_bs_t = 1.0 / bs_t;
                    let mut sq_t = 0.0f64;
                    for i in 0..n_pts {
                        if bokt_buf[i] {
                            let d = (bvt_buf[i] - bt_mean) * inv_bs_t - a_norm[i];
                            sq_t += d * d;
                        }
                    }
                    let mut pen_t = 0.0f64;
                    for p in 0..6 {
                        pen_t += lam[p] * th_try[p] * th_try[p];
                    }
                    let loss_t = 0.5 * (sq_t * inv_ok_t) + 0.5 * pen_t;
                    if loss_t < cur_loss - 1e-6 {
                        theta = th_try;
                        improved = true;
                        break;
                    }
                }
                if !improved || delta[0].hypot(delta[1]) < 0.08 {
                    break;
                }
            }

            // Final scoring pass at converged `theta`
            let mut wu_out = Vec::with_capacity(n_pts);
            let mut wv_out = Vec::with_capacity(n_pts);
            let mut bok_out = Vec::with_capacity(n_pts);
            let mut n_ok = 0usize;
            let mut b_sum = 0.0f64;
            for i in 0..n_pts {
                let u0 = un_s[i * 2];
                let u1 = un_s[i * 2 + 1];
                let wu = theta[0] + theta[2] * u0 + theta[3] * u1;
                let wv = theta[1] + theta[4] * u0 + theta[5] * u1;
                wu_out.push(wu);
                wv_out.push(wv);
                let cc = (bduv_s[i * 2] + wu - u0_o) * inv_sp;
                let rr = (bduv_s[i * 2 + 1] + wv - v0_o) * inv_sp;
                let (b0, b1, w00, w01, w10, w11, ok) =
                    bilinear_weights_and_ok(rr, cc, h, w, vd_s);
                bok_out.push(ok);
                if ok {
                    let bv = w00 * fd_s[b0]
                        + w01 * fd_s[b0 + 1]
                        + w10 * fd_s[b1]
                        + w11 * fd_s[b1 + 1];
                    let gx = w00 * gx_s_img[b0]
                        + w01 * gx_s_img[b0 + 1]
                        + w10 * gx_s_img[b1]
                        + w11 * gx_s_img[b1 + 1];
                    let gy = w00 * gy_s_img[b0]
                        + w01 * gy_s_img[b0 + 1]
                        + w10 * gy_s_img[b1]
                        + w11 * gy_s_img[b1 + 1];
                    bv_buf[i] = bv;
                    gxu_buf[i] = gx;
                    gyu_buf[i] = gy;
                    b_sum += bv;
                    n_ok += 1;
                }
            }
            if n_ok < min_joint_pixels {
                continue;
            }
            let inv_ok = 1.0 / (n_ok as f64);
            let b_mean = b_sum * inv_ok;
            let mut b_var = 0.0f64;
            let mut a_sub_sum = 0.0f64;
            for i in 0..n_pts {
                if bok_out[i] {
                    let d = bv_buf[i] - b_mean;
                    b_var += d * d;
                    a_sub_sum += a_norm[i];
                }
            }
            let b_std = (b_var * inv_ok).sqrt();
            if b_std <= 1e-9 {
                continue;
            }
            let a_sub_mean = a_sub_sum * inv_ok;
            let mut a_sub_var = 0.0f64;
            for i in 0..n_pts {
                if bok_out[i] {
                    let da = a_norm[i] - a_sub_mean;
                    a_sub_var += da * da;
                }
            }
            let a_sub_std = (a_sub_var * inv_ok).sqrt();
            if a_sub_std <= 1e-9 {
                continue;
            }
            let inv_b_std = 1.0 / b_std;
            let inv_a_sub_std = 1.0 / a_sub_std;

            let mut resid = Vec::with_capacity(n_ok);
            let mut gxs_out = Vec::with_capacity(n_ok);
            let mut gys_out = Vec::with_capacity(n_ok);
            let mut corr_sum = 0.0f64;
            let mut res_sq = 0.0f64;
            for i in 0..n_pts {
                if bok_out[i] {
                    let bn = (bv_buf[i] - b_mean) * inv_b_std;
                    let an_sub = (a_norm[i] - a_sub_mean) * inv_a_sub_std;
                    corr_sum += an_sub * bn;
                    let r_val = bn - a_norm[i];
                    res_sq += r_val * r_val;
                    resid.push(r_val);
                    gxs_out.push(gxu_buf[i] * inv_b_std);
                    gys_out.push(gyu_buf[i] * inv_b_std);
                }
            }
            let r_warp = (corr_sum * inv_ok).clamp(-1.0, 1.0);
            let mut pen = 0.0f64;
            for p in 0..6 {
                pen += lam[p] * theta[p] * theta[p];
            }
            let obj = 0.5 * (res_sq * inv_ok) + 0.5 * pen;
            if obj < best_obj {
                best_obj = obj;
                let lf = (theta[2] * theta[2]
                    + theta[3] * theta[3]
                    + theta[4] * theta[4]
                    + theta[5] * theta[5])
                    .sqrt()
                    / uv_scale;
                best_pack = Some(BestAffinePack {
                    theta,
                    r_warp,
                    n_ok,
                    bok: bok_out,
                    wu: wu_out,
                    wv: wv_out,
                    resid,
                    gx_s: gxs_out,
                    gy_s: gys_out,
                    lin_frob: lf,
                });
            }
        }
        best_pack
    });

    let dict = PyDict::new(py);
    match best {
        None => {
            dict.set_item("valid", false)?;
            dict.set_item("r_warp", 0.0f64)?;
        }
        Some(p) => {
            dict.set_item("valid", true)?;
            dict.set_item("theta", PyArray1::from_slice(py, &p.theta))?;
            dict.set_item("r_warp", p.r_warp)?;
            dict.set_item("n_ok", p.n_ok)?;
            dict.set_item("bok", PyArray1::from_vec(py, p.bok))?;
            dict.set_item("wu", PyArray1::from_vec(py, p.wu))?;
            dict.set_item("wv", PyArray1::from_vec(py, p.wv))?;
            dict.set_item("resid", PyArray1::from_vec(py, p.resid))?;
            dict.set_item("gx_s", PyArray1::from_vec(py, p.gx_s))?;
            dict.set_item("gy_s", PyArray1::from_vec(py, p.gy_s))?;
            dict.set_item("lin_frob", p.lin_frob)?;
        }
    }
    Ok(dict)
}

/// Exact fused Rust implementation of `_weighted_gauss_newton_affine_refit`
/// (`round10_8_registration.py`), used inside 4x4 spatial block-bootstrap CI refits.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn weighted_gauss_newton_affine_refit_f64<'py>(
    py: Python<'py>,
    a_vec: PyReadonlyArray1<'py, f64>,
    w_vec: PyReadonlyArray1<'py, f64>,
    un: PyReadonlyArray2<'py, f64>,
    base_dst_uv: PyReadonlyArray2<'py, f64>,
    u0_o: f64,
    v0_o: f64,
    inv_sp: f64,
    fb_2d: PyReadonlyArray2<'py, f64>,
    gx_um: PyReadonlyArray2<'py, f64>,
    gy_um: PyReadonlyArray2<'py, f64>,
    vd_2d: PyReadonlyArray2<'py, bool>,
    theta_init: PyReadonlyArray1<'py, f64>,
    min_eff_w: f64,
    n_iters: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64, bool)> {
    let a_arr = a_vec.as_array();
    let w_arr = w_vec.as_array();
    let un_arr = un.as_array();
    let bduv_arr = base_dst_uv.as_array();
    let fb_arr = fb_2d.as_array();
    let gx_arr = gx_um.as_array();
    let gy_arr = gy_um.as_array();
    let vd_arr = vd_2d.as_array();
    let th0_arr = theta_init.as_array();

    if th0_arr.len() != 6 {
        return Err(PyValueError::new_err("theta_init must have length 6"));
    }
    let (h, w) = (fb_arr.shape()[0], fb_arr.shape()[1]);
    let n_pts = a_arr.len();
    let a_s = a_arr.as_slice().ok_or_else(|| PyValueError::new_err("a_vec must be contiguous"))?;
    let w_s = w_arr.as_slice().ok_or_else(|| PyValueError::new_err("w_vec must be contiguous"))?;
    let un_s = un_arr.as_slice().ok_or_else(|| PyValueError::new_err("un must be contiguous"))?;
    let bduv_s = bduv_arr.as_slice().ok_or_else(|| PyValueError::new_err("base_dst_uv must be contiguous"))?;
    let fb_s = fb_arr.as_slice().ok_or_else(|| PyValueError::new_err("fb_2d must be contiguous"))?;
    let gx_s_img = gx_arr.as_slice().ok_or_else(|| PyValueError::new_err("gx_um must be contiguous"))?;
    let gy_s_img = gy_arr.as_slice().ok_or_else(|| PyValueError::new_err("gy_um must be contiguous"))?;
    let vd_s = vd_arr.as_slice().ok_or_else(|| PyValueError::new_err("vd_2d must be contiguous"))?;
    let th0_s = th0_arr.as_slice().ok_or_else(|| PyValueError::new_err("theta_init must be contiguous"))?;

    let mut theta = [th0_s[0], th0_s[1], th0_s[2], th0_s[3], th0_s[4], th0_s[5]];
    let (best_th, best_r, ok_any) = py.detach(|| {
        let lam = [0.0f64, 0.0f64, 0.12f64, 0.12f64, 0.12f64, 0.12f64];
        let mut best_r = -1e9_f64;
        let mut best_th = theta;
        let mut ok_any = false;

        let mut rr_buf = vec![0.0f64; n_pts];
        let mut cc_buf = vec![0.0f64; n_pts];
        let mut bv_buf = vec![0.0f64; n_pts];
        let mut wk_buf = vec![0.0f64; n_pts];

        for _ in 0..n_iters {
            let mut sw = 0.0f64;
            let mut sum_wa = 0.0f64;
            let mut sum_wb = 0.0f64;
            for i in 0..n_pts {
                let u0 = un_s[i * 2];
                let u1 = un_s[i * 2 + 1];
                let wu = theta[0] + theta[2] * u0 + theta[3] * u1;
                let wv = theta[1] + theta[4] * u0 + theta[5] * u1;
                let cc = (bduv_s[i * 2] + wu - u0_o) * inv_sp;
                let rr = (bduv_s[i * 2 + 1] + wv - v0_o) * inv_sp;
                rr_buf[i] = rr;
                cc_buf[i] = cc;
                let (b0, b1, w00, w01, w10, w11, ok) =
                    bilinear_weights_and_ok(rr, cc, h, w, vd_s);
                if ok && w_s[i] > 0.0 {
                    let bv = w00 * fb_s[b0]
                        + w01 * fb_s[b0 + 1]
                        + w10 * fb_s[b1]
                        + w11 * fb_s[b1 + 1];
                    let wk = w_s[i];
                    bv_buf[i] = bv;
                    wk_buf[i] = wk;
                    sw += wk;
                    sum_wa += wk * a_s[i];
                    sum_wb += wk * bv;
                } else {
                    wk_buf[i] = 0.0;
                }
            }
            if sw < min_eff_w {
                break;
            }
            let ma_w = sum_wa / sw;
            let mb_w = sum_wb / sw;
            let mut va = 0.0f64;
            let mut vb = 0.0f64;
            let mut cab = 0.0f64;
            for i in 0..n_pts {
                let wo = wk_buf[i];
                if wo > 0.0 {
                    let ac = a_s[i] - ma_w;
                    let bc = bv_buf[i] - mb_w;
                    va += wo * ac * ac;
                    vb += wo * bc * bc;
                    cab += wo * ac * bc;
                }
            }
            if va <= 1e-12 || vb <= 1e-12 {
                break;
            }
            let rc = cab / (va * vb).sqrt();
            if rc > best_r {
                best_r = rc;
                best_th = theta;
                ok_any = true;
            }
            let sa_inv = (sw / va).sqrt();
            let sb_inv = (sw / vb).sqrt();

            let mut h_mat = [[0.0f64; 6]; 6];
            let mut g_vec = [0.0f64; 6];
            for i in 0..n_pts {
                let wo = wk_buf[i];
                if wo <= 0.0 {
                    continue;
                }
                let r_res = (bv_buf[i] - mb_w) * sb_inv - (a_s[i] - ma_w) * sa_inv;
                let (b0, b1, w00, w01, w10, w11, _) =
                    bilinear_weights_and_ok(rr_buf[i], cc_buf[i], h, w, vd_s);
                let gxs_raw = w00 * gx_s_img[b0]
                    + w01 * gx_s_img[b0 + 1]
                    + w10 * gx_s_img[b1]
                    + w11 * gx_s_img[b1 + 1];
                let gys_raw = w00 * gy_s_img[b0]
                    + w01 * gy_s_img[b0 + 1]
                    + w10 * gy_s_img[b1]
                    + w11 * gy_s_img[b1 + 1];
                let gx_s = (if gxs_raw.is_finite() { gxs_raw } else { 0.0 }) * sb_inv;
                let gy_s = (if gys_raw.is_finite() { gys_raw } else { 0.0 }) * sb_inv;
                let u0 = un_s[i * 2];
                let u1 = un_s[i * 2 + 1];
                let j_row = [gx_s, gy_s, gx_s * u0, gx_s * u1, gy_s * u0, gy_s * u1];
                for r in 0..6 {
                    let jw_r = j_row[r] * wo;
                    g_vec[r] += jw_r * r_res;
                    for c in r..6 {
                        h_mat[r][c] += jw_r * j_row[c];
                    }
                }
            }
            for r in 0..6 {
                for c in r..6 {
                    h_mat[c][r] = h_mat[r][c];
                }
                h_mat[r][r] += sw * lam[r] + 1e-3;
            }
            let sol = match solve_6x6_f64(h_mat, g_vec) {
                Some(s) => s,
                None => break,
            };
            let mut step = [-sol[0], -sol[1], -sol[2], -sol[3], -sol[4], -sol[5]];
            let max_step = step[0].hypot(step[1]).max(1e-9);
            if max_step > 12.0 {
                let sc = 12.0 / max_step;
                for s in &mut step {
                    *s *= sc;
                }
            }
            theta[0] += step[0];
            theta[1] += step[1];
            let mut lin = [
                theta[2] + step[2],
                theta[3] + step[3],
                theta[4] + step[4],
                theta[5] + step[5],
            ];
            let lf = (lin[0] * lin[0] + lin[1] * lin[1] + lin[2] * lin[2] + lin[3] * lin[3]).sqrt();
            if lf > 0.35 {
                let sc = 0.35 / lf;
                for l in &mut lin {
                    *l *= sc;
                }
            }
            theta[2..6].copy_from_slice(&lin);
        }
        (best_th, best_r, ok_any)
    });

    Ok((PyArray1::from_slice(py, &best_th), best_r, ok_any))
}

/// Parallel Rayon replacement for Context-V9 `decoy_null` sliding-window ZNCC maxima,
/// avoiding thousands of `1.4 MB` `sliding_window_view.reshape` copies per pair.
#[pyfunction]
fn context_decoy_zncc_maxima_f64<'py>(
    py: Python<'py>,
    ta_norm: PyReadonlyArray1<'py, f64>,
    db_full: PyReadonlyArray2<'py, f64>,
    mb_full: PyReadonlyArray2<'py, bool>,
    boxes_yx: PyReadonlyArray2<'py, i64>,
    max_lag: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ta_a = ta_norm.as_array();
    let db_a = db_full.as_array();
    let mb_a = mb_full.as_array();
    let bx_a = boxes_yx.as_array();

    let (h, w) = (db_a.shape()[0], db_a.shape()[1]);
    if mb_a.shape() != [h, w] {
        return Err(PyValueError::new_err("db_full and mb_full shape mismatch"));
    }
    if bx_a.shape()[1] != 4 {
        return Err(PyValueError::new_err("boxes_yx must have shape (K, 4)"));
    }
    let ta_s = ta_a.as_slice().ok_or_else(|| PyValueError::new_err("ta_norm must be contiguous"))?;
    let db_s = db_a.as_slice().ok_or_else(|| PyValueError::new_err("db_full must be contiguous"))?;
    let mb_s = mb_a.as_slice().ok_or_else(|| PyValueError::new_err("mb_full must be contiguous"))?;
    let bx_s = bx_a.as_slice().ok_or_else(|| PyValueError::new_err("boxes_yx must be contiguous"))?;
    let n_boxes = bx_a.shape()[0];
    let n_pix_t = ta_s.len();

    let maxima = py.detach(|| -> Vec<f64> {
        let opts: Vec<Option<f64>> = (0..n_boxes)
            .into_par_iter()
            .map(|bi| {
                let q0 = bx_s[bi * 4];
                let q1 = bx_s[bi * 4 + 1];
                let p0 = bx_s[bi * 4 + 2];
                let p1 = bx_s[bi * 4 + 3];
                if q1 <= q0 || p1 <= p0 {
                    return None;
                }
                let th = (q1 - q0) as usize;
                let tw = (p1 - p0) as usize;
                if th * tw != n_pix_t {
                    return None;
                }
                let ml_i = max_lag as i64;
                if q0 - ml_i < 0
                    || (q1 + ml_i) > (h as i64)
                    || p0 - ml_i < 0
                    || (p1 + ml_i) > (w as i64)
                {
                    return None;
                }
                let r_start = (q0 - ml_i) as usize;
                let r_end = (q1 + ml_i) as usize;
                let c_start = (p0 - ml_i) as usize;
                let c_end = (p1 + ml_i) as usize;
                for r in r_start..r_end {
                    let row_mb = &mb_s[r * w + c_start..r * w + c_end];
                    if !row_mb.iter().all(|&v| v) {
                        return None;
                    }
                }

                let inv_n = 1.0 / (n_pix_t as f64);
                let n_lags = 2 * max_lag + 1;
                let mut best = f64::NEG_INFINITY;
                let mut any_ok = false;
                for dy in 0..n_lags {
                    let y_top = r_start + dy;
                    for dx in 0..n_lags {
                        let x_left = c_start + dx;
                        let mut sum_w = 0.0f64;
                        for tr in 0..th {
                            let row = &db_s[(y_top + tr) * w + x_left..(y_top + tr) * w + x_left + tw];
                            for &v in row {
                                sum_w += v;
                            }
                        }
                        let mean_w = sum_w * inv_n;
                        let mut var_w = 0.0f64;
                        let mut dot_wt = 0.0f64;
                        let mut ti = 0usize;
                        for tr in 0..th {
                            let row = &db_s[(y_top + tr) * w + x_left..(y_top + tr) * w + x_left + tw];
                            for &v in row {
                                let d = v - mean_w;
                                var_w += d * d;
                                dot_wt += d * ta_s[ti];
                                ti += 1;
                            }
                        }
                        let sd = (var_w * inv_n).sqrt();
                        if sd > 1e-8 {
                            let r_val = (dot_wt * inv_n) / sd;
                            if !any_ok || r_val > best {
                                best = r_val;
                                any_ok = true;
                            }
                        }
                    }
                }
                if any_ok {
                    Some(best)
                } else {
                    None
                }
            })
            .collect();
        opts.into_iter().flatten().collect()
    });

    Ok(PyArray1::from_vec(py, maxima))
}

/// Parallel Rayon scorer for Context-V9 `999`-draw search-aware surrogate maxima across
/// either full-tile or per-shift masked destination vectors (`gaal11_context_shadow.py`).
#[pyfunction]
fn context_search_null_maxima_f64<'py>(
    py: Python<'py>,
    surr_flat: PyReadonlyArray2<'py, f64>,
    bn_padded: PyReadonlyArray2<'py, f64>,
    masks_bool: PyReadonlyArray2<'py, bool>,
    all_full_mask: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s_arr = surr_flat.as_array();
    let b_arr = bn_padded.as_array();
    let m_arr = masks_bool.as_array();
    let (n_surr, n_pix) = (s_arr.shape()[0], s_arr.shape()[1]);
    let n_shifts = b_arr.shape()[0];
    if b_arr.shape()[1] != n_pix || m_arr.shape() != [n_shifts, n_pix] {
        return Err(PyValueError::new_err("Dimension mismatch in context_search_null_maxima_f64"));
    }
    let s_s = s_arr.as_slice().ok_or_else(|| PyValueError::new_err("surr_flat must be contiguous"))?;
    let b_s = b_arr.as_slice().ok_or_else(|| PyValueError::new_err("bn_padded must be contiguous"))?;
    let m_s = m_arr.as_slice().ok_or_else(|| PyValueError::new_err("masks_bool must be contiguous"))?;

    let out = py.detach(|| -> Vec<f64> {
        if n_shifts == 0 || n_pix == 0 {
            return vec![-2.0f64; n_surr];
        }
        let counts: Vec<usize> = (0..n_shifts)
            .map(|j| {
                m_s[j * n_pix..(j + 1) * n_pix]
                    .iter()
                    .filter(|&&f| f)
                    .count()
            })
            .collect();

        (0..n_surr)
            .into_par_iter()
            .map(|si| {
                let row_s = &s_s[si * n_pix..(si + 1) * n_pix];
                let mut best = -2.0f64;
                if all_full_mask {
                    let inv_n = 1.0 / (n_pix as f64);
                    let mean_s = row_s.iter().sum::<f64>() * inv_n;
                    let var_s = row_s
                        .iter()
                        .map(|&v| (v - mean_s) * (v - mean_s))
                        .sum::<f64>()
                        * inv_n;
                    let sd_s = (var_s.sqrt()).max(1e-8);
                    let scale = inv_n / sd_s;
                    for j in 0..n_shifts {
                        let row_b = &b_s[j * n_pix..(j + 1) * n_pix];
                        let mut dot = 0.0f64;
                        for k in 0..n_pix {
                            dot += (row_s[k] - mean_s) * row_b[k];
                        }
                        let r_val = dot * scale;
                        if r_val > best {
                            best = r_val;
                        }
                    }
                } else {
                    for j in 0..n_shifts {
                        let cnt = counts[j];
                        if cnt == 0 {
                            continue;
                        }
                        let inv_c = 1.0 / (cnt as f64);
                        let row_m = &m_s[j * n_pix..(j + 1) * n_pix];
                        let row_b = &b_s[j * n_pix..(j + 1) * n_pix];
                        let mut sum_s = 0.0f64;
                        for k in 0..n_pix {
                            if row_m[k] {
                                sum_s += row_s[k];
                            }
                        }
                        let mean_s = sum_s * inv_c;
                        let mut var_s = 0.0f64;
                        let mut dot = 0.0f64;
                        for k in 0..n_pix {
                            if row_m[k] {
                                let d = row_s[k] - mean_s;
                                var_s += d * d;
                                dot += d * row_b[k];
                            }
                        }
                        let sd_s = ((var_s * inv_c).sqrt()).max(1e-8);
                        let r_val = (dot * inv_c) / sd_s;
                        if r_val > best {
                            best = r_val;
                        }
                    }
                }
                best
            })
            .collect()
    });

    Ok(PyArray1::from_vec(py, out))
}

/// Fused 2D lag ZNCC surface scan matching `_evaluate_buffered_zncc_surface_harmonized`
/// (`round10_5_registration.py:2080-2120`) without building unused per-lag `shift_vecs` arrays.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn buffered_zncc_surface_scan_f64<'py>(
    py: Python<'py>,
    src_vals: PyReadonlyArray1<'py, f64>,
    base_dst_uv: PyReadonlyArray2<'py, f64>,
    field_dst: PyReadonlyArray2<'py, f64>,
    valid_dst: PyReadonlyArray2<'py, bool>,
    offsets_1d: PyReadonlyArray1<'py, f64>,
    u0_o: f64,
    v0_o: f64,
    inv_sp: f64,
    max_r2: f64,
    center_idx: usize,
    min_joint_pixels: usize,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
)> {
    let sv_arr = src_vals.as_array();
    let bduv_arr = base_dst_uv.as_array();
    let fd_arr = field_dst.as_array();
    let vd_arr = valid_dst.as_array();
    let off_arr = offsets_1d.as_array();
    let m_pts = sv_arr.len();
    let n_grid = off_arr.len();
    if bduv_arr.shape() != [m_pts, 2] {
        return Err(PyValueError::new_err("base_dst_uv must have shape (M, 2)"));
    }
    let (hb, wb) = (fd_arr.shape()[0], fd_arr.shape()[1]);
    if vd_arr.shape() != [hb, wb] {
        return Err(PyValueError::new_err("valid_dst shape must match field_dst"));
    }
    let sv_s = sv_arr.as_slice().ok_or_else(|| PyValueError::new_err("src_vals must be contiguous"))?;
    let bduv_s = bduv_arr.as_slice().ok_or_else(|| PyValueError::new_err("base_dst_uv must be contiguous"))?;
    let fd_s = fd_arr.as_slice().ok_or_else(|| PyValueError::new_err("field_dst must be contiguous"))?;
    let vd_s = vd_arr.as_slice().ok_or_else(|| PyValueError::new_err("valid_dst must be contiguous"))?;
    let off_s = off_arr.as_slice().ok_or_else(|| PyValueError::new_err("offsets_1d must be contiguous"))?;

    let (zncc_flat, nov_flat, dst0_vec, ov0_vec, sc_u, sc_v) = py.detach(|| {
        let mut zncc = vec![f64::NAN; n_grid * n_grid];
        let mut nov = vec![0i64; n_grid * n_grid];
        let mut dst0 = vec![0.0f64; m_pts];
        let mut ov0 = vec![false; m_pts];
        let mut coords_u = Vec::<i32>::with_capacity(n_grid * n_grid);
        let mut coords_v = Vec::<i32>::with_capacity(n_grid * n_grid);

        if hb < 2 || wb < 2 || m_pts == 0 {
            return (zncc, nov, dst0, ov0, coords_u, coords_v);
        }
        let h_max_in = (hb as f64) - 1.0 - 1e-9;
        let w_max_in = (wb as f64) - 1.0 - 1e-9;
        let h_clip_hi = (hb - 2) as f64;
        let w_clip_hi = (wb - 2) as f64;

        let mut va_buf = Vec::<f64>::with_capacity(m_pts);
        let mut vb_buf = Vec::<f64>::with_capacity(m_pts);

        for (iu, &du) in off_s.iter().enumerate() {
            for (iv, &dv) in off_s.iter().enumerate() {
                if du * du + dv * dv > max_r2 {
                    continue;
                }
                let is_center = iu == center_idx && iv == center_idx;
                va_buf.clear();
                vb_buf.clear();
                let mut sum_a = 0.0f64;
                let mut sum_b = 0.0f64;

                for k in 0..m_pts {
                    let cc = (bduv_s[2 * k] + du - u0_o) * inv_sp;
                    let rr = (bduv_s[2 * k + 1] + dv - v0_o) * inv_sp;
                    let in_b = rr >= 0.0 && rr <= h_max_in && cc >= 0.0 && cc <= w_max_in;
                    if !in_b {
                        continue;
                    }
                    let rc = rr.clamp(0.0, h_clip_hi);
                    let cc_c = cc.clamp(0.0, w_clip_hi);
                    let r0f = rc.floor();
                    let c0f = cc_c.floor();
                    let r0 = r0f as usize;
                    let c0 = c0f as usize;
                    let fr = (rr - r0f).clamp(0.0, 1.0);
                    let fc = (cc - c0f).clamp(0.0, 1.0);
                    let w00 = (1.0 - fr) * (1.0 - fc);
                    let w01 = (1.0 - fr) * fc;
                    let w10 = fr * (1.0 - fc);
                    let w11 = fr * fc;
                    let idx00 = r0 * wb + c0;
                    let idx01 = idx00 + 1;
                    let idx10 = idx00 + wb;
                    let idx11 = idx10 + 1;
                    let ok = (w00 <= 1e-12 || vd_s[idx00])
                        && (w01 <= 1e-12 || vd_s[idx01])
                        && (w10 <= 1e-12 || vd_s[idx10])
                        && (w11 <= 1e-12 || vd_s[idx11]);
                    if !ok {
                        continue;
                    }
                    let bv = w00 * fd_s[idx00]
                        + w01 * fd_s[idx01]
                        + w10 * fd_s[idx10]
                        + w11 * fd_s[idx11];
                    if is_center {
                        dst0[k] = bv;
                        ov0[k] = true;
                    }
                    let av = sv_s[k];
                    sum_a += av;
                    sum_b += bv;
                    va_buf.push(av);
                    vb_buf.push(bv);
                }

                let n_ok = va_buf.len();
                nov[iu * n_grid + iv] = n_ok as i64;
                if n_ok < min_joint_pixels {
                    continue;
                }
                let inv_n = 1.0 / (n_ok as f64);
                let mean_a = sum_a * inv_n;
                let mean_b = sum_b * inv_n;
                let mut da = 0.0f64;
                let mut db = 0.0f64;
                let mut dot = 0.0f64;
                for i in 0..n_ok {
                    let ma = va_buf[i] - mean_a;
                    let mb = vb_buf[i] - mean_b;
                    da += ma * ma;
                    db += mb * mb;
                    dot += ma * mb;
                }
                if da <= 1e-12 || db <= 1e-12 {
                    continue;
                }
                zncc[iu * n_grid + iv] = (dot / (da * db).sqrt()).clamp(-1.0, 1.0);
                coords_u.push(iu as i32);
                coords_v.push(iv as i32);
            }
        }
        (zncc, nov, dst0, ov0, coords_u, coords_v)
    });

    Ok((
        PyArray1::from_vec(py, zncc_flat),
        PyArray1::from_vec(py, nov_flat),
        PyArray1::from_vec(py, dst0_vec),
        PyArray1::from_vec(py, ov0_vec),
        PyArray1::from_vec(py, sc_u),
        PyArray1::from_vec(py, sc_v),
    ))
}

/// Fused concatenated bilinear gather builder matching `_precompute_vectorized_shifts`
/// (`round10_7_registration.py`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn precompute_vectorized_shifts_f64<'py>(
    py: Python<'py>,
    valid_dst: PyReadonlyArray2<'py, bool>,
    offsets_1d: PyReadonlyArray1<'py, f64>,
    base_dst_uv: PyReadonlyArray2<'py, f64>,
    shift_iu: PyReadonlyArray1<'py, i32>,
    shift_iv: PyReadonlyArray1<'py, i32>,
    u0_o: f64,
    v0_o: f64,
    inv_sp: f64,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let vd_arr = valid_dst.as_array();
    let off_arr = offsets_1d.as_array();
    let bduv_arr = base_dst_uv.as_array();
    let siu_arr = shift_iu.as_array();
    let siv_arr = shift_iv.as_array();
    let (hb, wb) = (vd_arr.shape()[0], vd_arr.shape()[1]);
    let m_pts = bduv_arr.shape()[0];
    let n_sh = siu_arr.len();
    if bduv_arr.shape()[1] != 2 || siv_arr.len() != n_sh {
        return Err(PyValueError::new_err("Invalid shapes in precompute_vectorized_shifts_f64"));
    }
    let vd_s = vd_arr.as_slice().ok_or_else(|| PyValueError::new_err("valid_dst must be contiguous"))?;
    let off_s = off_arr.as_slice().ok_or_else(|| PyValueError::new_err("offsets_1d must be contiguous"))?;
    let bduv_s = bduv_arr.as_slice().ok_or_else(|| PyValueError::new_err("base_dst_uv must be contiguous"))?;
    let siu_s = siu_arr.as_slice().ok_or_else(|| PyValueError::new_err("shift_iu must be contiguous"))?;
    let siv_s = siv_arr.as_slice().ok_or_else(|| PyValueError::new_err("shift_iv must be contiguous"))?;

    let (iu_out, iv_out, starts, counts, a_idx, r0_cat, c0_cat, w00_cat, w01_cat, w10_cat, w11_cat) = py.detach(|| {
        let cap = n_sh * m_pts;
        let mut iu_l = Vec::<i32>::with_capacity(n_sh);
        let mut iv_l = Vec::<i32>::with_capacity(n_sh);
        let mut starts_l = Vec::<i64>::with_capacity(n_sh);
        let mut counts_l = Vec::<f64>::with_capacity(n_sh);
        let mut a_l = Vec::<i32>::with_capacity(cap);
        let mut r0_l = Vec::<i32>::with_capacity(cap);
        let mut c0_l = Vec::<i32>::with_capacity(cap);
        let mut w00_l = Vec::<f64>::with_capacity(cap);
        let mut w01_l = Vec::<f64>::with_capacity(cap);
        let mut w10_l = Vec::<f64>::with_capacity(cap);
        let mut w11_l = Vec::<f64>::with_capacity(cap);
        if hb < 2 || wb < 2 || m_pts == 0 || n_sh == 0 {
            return (iu_l, iv_l, starts_l, counts_l, a_l, r0_l, c0_l, w00_l, w01_l, w10_l, w11_l);
        }
        let h_max_in = (hb as f64) - 1.0 - 1e-9;
        let w_max_in = (wb as f64) - 1.0 - 1e-9;
        let h_clip_hi = (hb - 2) as f64;
        let w_clip_hi = (wb - 2) as f64;

        let mut cur = 0i64;
        let mut tmp_a = Vec::<i32>::with_capacity(m_pts);
        let mut tmp_r0 = Vec::<i32>::with_capacity(m_pts);
        let mut tmp_c0 = Vec::<i32>::with_capacity(m_pts);
        let mut tmp_w00 = Vec::<f64>::with_capacity(m_pts);
        let mut tmp_w01 = Vec::<f64>::with_capacity(m_pts);
        let mut tmp_w10 = Vec::<f64>::with_capacity(m_pts);
        let mut tmp_w11 = Vec::<f64>::with_capacity(m_pts);

        for s_i in 0..n_sh {
            let iu = siu_s[s_i] as usize;
            let iv = siv_s[s_i] as usize;
            let du = off_s[iu];
            let dv = off_s[iv];
            tmp_a.clear();
            tmp_r0.clear();
            tmp_c0.clear();
            tmp_w00.clear();
            tmp_w01.clear();
            tmp_w10.clear();
            tmp_w11.clear();

            for k in 0..m_pts {
                let cc = (bduv_s[2 * k] + du - u0_o) * inv_sp;
                let rr = (bduv_s[2 * k + 1] + dv - v0_o) * inv_sp;
                if !(rr >= 0.0 && rr <= h_max_in && cc >= 0.0 && cc <= w_max_in) {
                    continue;
                }
                let r0f = rr.clamp(0.0, h_clip_hi).floor();
                let c0f = cc.clamp(0.0, w_clip_hi).floor();
                let r0 = r0f as usize;
                let c0 = c0f as usize;
                let fr = (rr - r0f).clamp(0.0, 1.0);
                let fc = (cc - c0f).clamp(0.0, 1.0);
                let w00 = (1.0 - fr) * (1.0 - fc);
                let w01 = (1.0 - fr) * fc;
                let w10 = fr * (1.0 - fc);
                let w11 = fr * fc;
                let idx00 = r0 * wb + c0;
                let ok = (w00 <= 1e-12 || vd_s[idx00])
                    && (w01 <= 1e-12 || vd_s[idx00 + 1])
                    && (w10 <= 1e-12 || vd_s[idx00 + wb])
                    && (w11 <= 1e-12 || vd_s[idx00 + wb + 1]);
                if !ok {
                    continue;
                }
                tmp_a.push(k as i32);
                tmp_r0.push(r0 as i32);
                tmp_c0.push(c0 as i32);
                tmp_w00.push(w00);
                tmp_w01.push(w01);
                tmp_w10.push(w10);
                tmp_w11.push(w11);
            }
            if tmp_a.len() < 2 {
                continue;
            }
            let cnt = tmp_a.len();
            iu_l.push(siu_s[s_i]);
            iv_l.push(siv_s[s_i]);
            starts_l.push(cur);
            counts_l.push(cnt as f64);
            cur += cnt as i64;
            a_l.extend_from_slice(&tmp_a);
            r0_l.extend_from_slice(&tmp_r0);
            c0_l.extend_from_slice(&tmp_c0);
            w00_l.extend_from_slice(&tmp_w00);
            w01_l.extend_from_slice(&tmp_w01);
            w10_l.extend_from_slice(&tmp_w10);
            w11_l.extend_from_slice(&tmp_w11);
        }
        (iu_l, iv_l, starts_l, counts_l, a_l, r0_l, c0_l, w00_l, w01_l, w10_l, w11_l)
    });

    Ok((
        PyArray1::from_vec(py, iu_out),
        PyArray1::from_vec(py, iv_out),
        PyArray1::from_vec(py, starts),
        PyArray1::from_vec(py, counts),
        PyArray1::from_vec(py, a_idx),
        PyArray1::from_vec(py, r0_cat),
        PyArray1::from_vec(py, c0_cat),
        PyArray1::from_vec(py, w00_cat),
        PyArray1::from_vec(py, w01_cat),
        PyArray1::from_vec(py, w10_cat),
        PyArray1::from_vec(py, w11_cat),
    ))
}

/// Zero-allocation 3D chart trilinear gather + multi-station linear footprint projection
/// for the 99-draw 3D operator null (`compute_unified_surface_chart_3d_operator_null_v108`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn project_3d_chart_to_surfaces_f64<'py>(
    py: Python<'py>,
    slices: PyReadonlyArray3<'py, f64>,
    i_nu: PyReadonlyArray1<'py, i32>,
    i_t1: PyReadonlyArray1<'py, i32>,
    i_t2: PyReadonlyArray1<'py, i32>,
    f_nu: PyReadonlyArray1<'py, f64>,
    f_t1: PyReadonlyArray1<'py, f64>,
    f_t2: PyReadonlyArray1<'py, f64>,
    idx_a: PyReadonlyArray2<'py, i32>,
    wa_clean: PyReadonlyArray2<'py, f64>,
    idx_b: PyReadonlyArray2<'py, i32>,
    wb_clean: PyReadonlyArray2<'py, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let sl_arr = slices.as_array();
    let inu_arr = i_nu.as_array();
    let it1_arr = i_t1.as_array();
    let it2_arr = i_t2.as_array();
    let fnu_arr = f_nu.as_array();
    let ft1_arr = f_t1.as_array();
    let ft2_arr = f_t2.as_array();
    let ia_arr = idx_a.as_array();
    let wa_arr = wa_clean.as_array();
    let ib_arr = idx_b.as_array();
    let wb_arr = wb_clean.as_array();

    let (n_nu, h_t, w_t) = (sl_arr.shape()[0], sl_arr.shape()[1], sl_arr.shape()[2]);
    let n_act = inu_arr.len();
    if it1_arr.len() != n_act || it2_arr.len() != n_act || fnu_arr.len() != n_act || ft1_arr.len() != n_act || ft2_arr.len() != n_act {
        return Err(PyValueError::new_err("Active voxel coordinate vectors must have identical length"));
    }
    let (n_a, k_a) = (ia_arr.shape()[0], ia_arr.shape()[1]);
    let (n_b, k_b) = (ib_arr.shape()[0], ib_arr.shape()[1]);
    if wa_arr.shape() != [n_a, k_a] || wb_arr.shape() != [n_b, k_b] {
        return Err(PyValueError::new_err("Footprint index/weight shape mismatch"));
    }

    let sl_s = sl_arr.as_slice().ok_or_else(|| PyValueError::new_err("slices must be contiguous"))?;
    let inu_s = inu_arr.as_slice().ok_or_else(|| PyValueError::new_err("i_nu must be contiguous"))?;
    let it1_s = it1_arr.as_slice().ok_or_else(|| PyValueError::new_err("i_t1 must be contiguous"))?;
    let it2_s = it2_arr.as_slice().ok_or_else(|| PyValueError::new_err("i_t2 must be contiguous"))?;
    let fnu_s = fnu_arr.as_slice().ok_or_else(|| PyValueError::new_err("f_nu must be contiguous"))?;
    let ft1_s = ft1_arr.as_slice().ok_or_else(|| PyValueError::new_err("f_t1 must be contiguous"))?;
    let ft2_s = ft2_arr.as_slice().ok_or_else(|| PyValueError::new_err("f_t2 must be contiguous"))?;
    let ia_s = ia_arr.as_slice().ok_or_else(|| PyValueError::new_err("idx_a must be contiguous"))?;
    let wa_s = wa_arr.as_slice().ok_or_else(|| PyValueError::new_err("wa_clean must be contiguous"))?;
    let ib_s = ib_arr.as_slice().ok_or_else(|| PyValueError::new_err("idx_b must be contiguous"))?;
    let wb_s = wb_arr.as_slice().ok_or_else(|| PyValueError::new_err("wb_clean must be contiguous"))?;

    let (vals_a, vals_b) = py.detach(|| {
        let s_nu = h_t * w_t;
        let mut u_act = vec![0.0f64; n_act];
        for v in 0..n_act {
            let z0 = (inu_s[v] as usize).min(n_nu.saturating_sub(2));
            let y0 = (it1_s[v] as usize).min(h_t.saturating_sub(2));
            let x0 = (it2_s[v] as usize).min(w_t.saturating_sub(2));
            let fz = fnu_s[v];
            let fy = ft1_s[v];
            let fx = ft2_s[v];
            let wz0 = 1.0 - fz;
            let wy0 = 1.0 - fy;
            let wx0 = 1.0 - fx;
            let base = z0 * s_nu + y0 * w_t + x0;
            // Exact same 8-corner summation order as Python `for d0.. for d1.. for d2..`
            let mut acc = 0.0f64;
            acc += (wz0 * wy0 * wx0) * sl_s[base];
            acc += (wz0 * wy0 * fx) * sl_s[base + 1];
            acc += (wz0 * fy * wx0) * sl_s[base + w_t];
            acc += (wz0 * fy * fx) * sl_s[base + w_t + 1];
            let base1 = base + s_nu;
            acc += (fz * wy0 * wx0) * sl_s[base1];
            acc += (fz * wy0 * fx) * sl_s[base1 + 1];
            acc += (fz * fy * wx0) * sl_s[base1 + w_t];
            acc += (fz * fy * fx) * sl_s[base1 + w_t + 1];
            u_act[v] = acc;
        }

        let mut out_a = vec![0.0f64; n_a];
        for p in 0..n_a {
            let off = p * k_a;
            let mut acc = 0.0f64;
            for k in 0..k_a {
                let w = wa_s[off + k];
                if w != 0.0 {
                    acc += w * u_act[ia_s[off + k] as usize];
                }
            }
            out_a[p] = acc;
        }

        let mut out_b = vec![0.0f64; n_b];
        for q in 0..n_b {
            let off = q * k_b;
            let mut acc = 0.0f64;
            for k in 0..k_b {
                let w = wb_s[off + k];
                if w != 0.0 {
                    acc += w * u_act[ib_s[off + k] as usize];
                }
            }
            out_b[q] = acc;
        }

        (out_a, out_b)
    });

    Ok((PyArray1::from_vec(py, vals_a), PyArray1::from_vec(py, vals_b)))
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
    m.add_function(wrap_pyfunction!(voronoi_cellular_walls_flat_f64, m)?)?;
    m.add_function(wrap_pyfunction!(d2_exact_stencil_var_factor_f64, m)?)?;
    m.add_function(wrap_pyfunction!(vectorized_lag_zncc_grid_flat_f64, m)?)?;
    m.add_function(wrap_pyfunction!(fast_constrained_affine_fit_f64, m)?)?;
    m.add_function(wrap_pyfunction!(weighted_gauss_newton_affine_refit_f64, m)?)?;
    m.add_function(wrap_pyfunction!(context_decoy_zncc_maxima_f64, m)?)?;
    m.add_function(wrap_pyfunction!(context_search_null_maxima_f64, m)?)?;
    m.add_function(wrap_pyfunction!(buffered_zncc_surface_scan_f64, m)?)?;
    m.add_function(wrap_pyfunction!(precompute_vectorized_shifts_f64, m)?)?;
    m.add_function(wrap_pyfunction!(project_3d_chart_to_surfaces_f64, m)?)?;
    m.add_function(wrap_pyfunction!(build_metadata, m)?)?;
    Ok(())
}
