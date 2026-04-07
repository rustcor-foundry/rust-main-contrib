//! Stabilization-path tests for portable SIMD operations used in latency-
//! sensitive financial and order-book workloads.
//!
//! These tests cover patterns that matter for real trading systems:
//!
//!  - Fixed-point price × quantity products computed in SIMD lanes.
//!  - Horizontal min/max for best-bid / best-ask detection.
//!  - Masked conditional updates (e.g. apply fill only to active orders).
//!  - Scatter / gather via splat + element select.
//!  - `from_array` / `to_array` round-trip stability.
//!
//! They serve as stabilization signal: if these operations compile, produce
//! correct results, and are not marked as panicking or UB by Miri, the
//! portable SIMD API surface they exercise is ready for broader use.

#![feature(portable_simd)]

use core_simd::simd::prelude::*;

// ── fixed-point helpers ──────────────────────────────────────────────────────
//
// Photon represents `Price` and `Quantity` as scaled integers (basis-point
// fixed-point).  A notional calculation for N orders can be done entirely in
// SIMD with no FPU involvement on platforms that lack fast f64.

const BPS: i64 = 10_000; // 1.0 == 10_000 in 4-decimal fixed-point

fn to_fp(x: f64) -> i64 {
    (x * BPS as f64) as i64
}

fn from_fp(x: i64) -> f64 {
    x as f64 / BPS as f64
}

/// Compute notional = sum(price[i] × qty[i]) over 4 lanes using i64 SIMD.
#[test]
fn fixed_point_notional_4_lanes() {
    let prices = Simd::<i64, 4>::from_array([
        to_fp(1.05),
        to_fp(1.06),
        to_fp(1.07),
        to_fp(1.08),
    ]);
    let qtys = Simd::<i64, 4>::from_array([
        to_fp(100.0),
        to_fp(200.0),
        to_fp(150.0),
        to_fp(50.0),
    ]);

    // Scaled product: (price × qty) / BPS  (one scale factor cancels)
    let products = (prices * qtys) / Simd::splat(BPS);
    let lanes: [i64; 4] = products.to_array();

    let expected: [f64; 4] = [105.0, 212.0, 160.5, 54.0];
    for (lane, &exp) in lanes.iter().zip(expected.iter()) {
        let got = from_fp(*lane);
        assert!(
            (got - exp).abs() < 0.01,
            "lane mismatch: got {got:.4}, expected {exp:.4}"
        );
    }
}

// ── horizontal reductions ────────────────────────────────────────────────────
//
// Best-bid detection: find the maximum price across 8 price levels.

#[test]
fn horizontal_max_best_bid() {
    let bids = Simd::<i64, 8>::from_array([
        to_fp(1.01),
        to_fp(1.03),
        to_fp(1.05), // ← best bid
        to_fp(1.02),
        to_fp(0.99),
        to_fp(1.00),
        to_fp(1.04),
        to_fp(1.02),
    ]);

    let best = bids.reduce_max();
    assert_eq!(best, to_fp(1.05));
}

#[test]
fn horizontal_min_best_ask() {
    let asks = Simd::<i64, 8>::from_array([
        to_fp(1.06),
        to_fp(1.08),
        to_fp(1.07),
        to_fp(1.05), // ← best ask
        to_fp(1.09),
        to_fp(1.10),
        to_fp(1.06),
        to_fp(1.07),
    ]);

    let best = asks.reduce_min();
    assert_eq!(best, to_fp(1.05));
}

// ── horizontal sum ────────────────────────────────────────────────────────────
//
// Total fill quantity across 8 order slots.

#[test]
fn horizontal_sum_fill_quantity() {
    let fills = Simd::<i64, 8>::from_array([
        to_fp(10.0),
        to_fp(20.0),
        to_fp(0.0),
        to_fp(5.0),
        to_fp(15.0),
        to_fp(0.0),
        to_fp(30.0),
        to_fp(0.0),
    ]);

    let total = fills.reduce_sum();
    assert_eq!(total, to_fp(80.0));
}

// ── masked conditional update ────────────────────────────────────────────────
//
// Apply a fill price only to active (non-zero quantity) order slots.

#[test]
fn masked_fill_price_update() {
    let qtys = Simd::<i64, 4>::from_array([
        to_fp(100.0),
        to_fp(0.0),  // inactive
        to_fp(50.0),
        to_fp(0.0),  // inactive
    ]);
    let fill_price = Simd::<i64, 4>::splat(to_fp(1.05));
    let prev_price = Simd::<i64, 4>::splat(to_fp(0.0));

    // active[i] = qtys[i] != 0
    let active: Mask<i64, 4> = qtys.simd_ne(Simd::splat(0i64));

    // new_price[i] = active[i] ? fill_price[i] : prev_price[i]
    let new_price = active.select(fill_price, prev_price);
    let result = new_price.to_array();

    assert_eq!(result[0], to_fp(1.05)); // active
    assert_eq!(result[1], to_fp(0.0));  // inactive — unchanged
    assert_eq!(result[2], to_fp(1.05)); // active
    assert_eq!(result[3], to_fp(0.0));  // inactive — unchanged
}

// ── round-trip stability ──────────────────────────────────────────────────────
//
// `from_array` followed by `to_array` must be the identity.

#[test]
fn from_to_array_identity_i64x4() {
    let data = [to_fp(1.0), to_fp(2.5), to_fp(-3.0), to_fp(0.0)];
    let v = Simd::<i64, 4>::from_array(data);
    assert_eq!(v.to_array(), data);
}

#[test]
fn from_to_array_identity_f64x4() {
    let data = [1.05_f64, 1.06, 1.07, 1.08];
    let v = Simd::<f64, 4>::from_array(data);
    assert_eq!(v.to_array(), data);
}

// ── SIMD compare and select ───────────────────────────────────────────────────
//
// Choose between two price levels based on a comparison.

#[test]
fn simd_select_better_price() {
    let bid = Simd::<f64, 4>::from_array([1.05, 1.06, 1.04, 1.07]);
    let threshold = Simd::<f64, 4>::splat(1.055);

    // active slots: bid > threshold
    let above: Mask<i64, 4> = bid.simd_gt(threshold);

    let signal = above.select(Simd::splat(1.0_f64), Simd::splat(0.0_f64));
    let result = signal.to_array();

    // Only indices 1 (1.06) and 3 (1.07) are above 1.055
    assert_eq!(result[0], 0.0); // 1.05 ≤ 1.055
    assert_eq!(result[1], 1.0); // 1.06 > 1.055
    assert_eq!(result[2], 0.0); // 1.04 ≤ 1.055
    assert_eq!(result[3], 1.0); // 1.07 > 1.055
}

// ── splat + arithmetic ────────────────────────────────────────────────────────
//
// Apply a uniform spread to all price levels.

#[test]
fn splat_spread_adjustment() {
    let mid = Simd::<f64, 4>::from_array([1.05, 1.10, 1.15, 1.20]);
    let half_spread = Simd::<f64, 4>::splat(0.005);

    let bids = mid - half_spread;
    let asks = mid + half_spread;

    let bid_arr = bids.to_array();
    let ask_arr = asks.to_array();

    for i in 0..4 {
        assert!((ask_arr[i] - bid_arr[i] - 0.01).abs() < f64::EPSILON * 4.0,
            "spread mismatch at index {i}: ask={}, bid={}", ask_arr[i], bid_arr[i]);
    }
}
