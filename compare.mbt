///|
#derive(ToJson)
pub(all) struct Stats {
  n : Int32
  median_us : Double
  mad_us : Double
}

///|
#derive(ToJson)
pub(all) struct Delta {
  key : CaseKey
  baseline : Stats?
  candidate : Stats?
  change_pct : Double?
  status : String
}

///|
#derive(ToJson)
pub(all) struct Report {
  format : String
  threshold_pct : Double
  min_samples : Int32
  ignored_baseline : Int32
  ignored_candidate : Int32
  matched : Int32
  regressions : Int32
  rows : Array[Delta]
}

///|
/// The caller provides a nonempty scratch array. Avoid (a + b) overflow.
fn median(xs : Array[Double]) -> Double {
  xs.sort()
  let mid = xs.length() / 2
  if xs.length() % 2 == 1 {
    xs[mid]
  } else {
    let lo = xs[mid - 1]
    lo + (xs[mid] - lo) * 0.5
  }
}

///|
fn stats(source : Array[Double]) -> Stats {
  let center = median(source.copy())
  let mad = median(source.map(fn(x) { (x - center).abs() }))
  { n: source.length(), median_us: center, mad_us: mad, }
}

///|
fn valid_samples(run : Run) -> Bool {
  if run.samples.is_empty() {
    return false
  }
  for _, values in run.samples {
    if values.is_empty() {
      return false
    }
    for x in values {
      if !x.is_finite() || x <= 0.0 {
        return false
      }
    }
  }
  true
}

///|
/// Subtracting nearly equal rounded medians can put a tie just over the
/// threshold (e.g. 1 -> 1.05 yields 5.000000000000004%). Allow for rounding
/// of both inputs in percentage points. Zero remains an exact comparison.
fn within_threshold(pct : Double, threshold : Double) -> Bool {
  let magnitude = pct.abs()
  if threshold == 0.0 {
    return magnitude == 0.0
  }
  let rounding = 2.0 * 2.220446049250313e-16 * (100.0 + magnitude)
  magnitude <= threshold || magnitude - threshold <= rounding
}

///|
/// Match exact workloads. MAD is a guard against jitter, not a confidence interval.
pub fn compare(
  before : Run,
  after : Run,
  threshold_pct~ : Double = 5.0,
  min_samples~ : Int32 = 3,
) -> Result[Report, String] {
  if !threshold_pct.is_finite() || threshold_pct < 0.0 || min_samples < 1 {
    return Err("invalid threshold or minimum sample count")
  }
  if before.format != after.format {
    return Err("cannot compare event latency with summed kernel time")
  }
  if !valid_samples(before) || !valid_samples(after) {
    return Err("runs must contain non-empty, finite, positive measurements")
  }
  let keys = before.samples.keys().to_array()
  for key in after.samples.keys() {
    if !before.samples.contains(key) {
      keys.push(key)
    }
  }
  keys.sort()
  let rows : Array[Delta] = []
  let mut matched = 0
  let mut regressions = 0
  for key in keys {
    let baseline = before.samples.get(key).map(stats)
    let candidate = after.samples.get(key).map(stats)
    let (status, change_pct) = match (baseline, candidate) {
      (Some(a), Some(b)) => {
        matched += 1
        let diff = b.median_us - a.median_us
        let pct = diff / a.median_us * 100.0
        if !pct.is_finite() {
          return Err("latency ratio overflow")
        }
        let status = if a.n < min_samples || b.n < min_samples {
          "sparse"
        } else if within_threshold(pct, threshold_pct) {
          "stable"
        } else if diff.abs() <= 3.0 * a.mad_us.max(b.mad_us) {
          "noisy"
        } else if diff > 0.0 {
          regressions += 1
          "slower"
        } else {
          "faster"
        }
        (status, Some(pct))
      }
      (Some(_), None) => ("removed", None)
      _ => ("added", None)
    }
    rows.push({ key, baseline, candidate, change_pct, status, })
  }
  Ok({
    format: before.format,
    threshold_pct,
    min_samples,
    ignored_baseline: before.ignored_kernels,
    ignored_candidate: after.ignored_kernels,
    matched,
    regressions,
    rows,
  })
}
