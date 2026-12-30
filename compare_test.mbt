///|
fn compare_samples(old : String, new : String) -> @kernel_delta.Report raise {
  let header = "op,shape,dtype,device,time,unit\n"
  guard @kernel_delta.parse_csv(header + old) is Ok(a) else {
    fail("bad baseline")
  }
  guard @kernel_delta.parse_csv(header + new) is Ok(b) else {
    fail("bad candidate")
  }
  guard @kernel_delta.compare(a, b) is Ok(report) else {
    fail("comparison failed")
  }
  report
}

///|
fn times(xs : Array[Int32]) -> String {
  xs.map(fn(x) { "a,32,f16,gpu,\{x},us\n" }).join("")
}

///|
test "isolated outlier cannot mask an actual regression" {
  let r = compare_samples(times([100, 100, 9999]), times([120, 120, 120]))
  assert_eq(r.regressions, 1)
  assert_eq(r.rows[0].change_pct, Some(20.0))
}

///|
test "different input mix does not pool distinct shapes" {
  let fast = times([100, 100, 100])
  let slow = times([400, 400, 400]).replace_all(old=",32,", new=",64,")
  let r = compare_samples(fast + fast + slow, slow + slow + fast)
  assert_eq(r.matched, 2)
  assert_eq(r.regressions, 0)
  assert_eq(r.rows[0].status, "stable")
  assert_eq(r.rows[1].status, "stable")
}

///|
test "device and precision changes cannot be paired" {
  let a = times([1, 1, 1])
  for
    b in [
      a.replace_all(old="gpu", new="cpu"),
      a.replace_all(old="f16", new="f32"),
    ] {
    let r = compare_samples(a, b)
    assert_eq(r.matched, 0)
    assert_eq(r.rows.length(), 2)
    assert_true(r.rows[0].change_pct is None)
  }
}

///|
test "noisy and sparse cases do not trigger regression" {
  let a = times([100, 100, 100])
  assert_eq(compare_samples(a, times([80, 120, 160])).rows[0].status, "noisy")
  assert_eq(compare_samples(a, times([400])).rows[0].status, "sparse")
}

///|
test "even median, threshold equality and speedup" {
  let a = times([99, 101, 102, 98])
  assert_eq(compare_samples(a, times([105, 105, 105])).rows[0].status, "stable")
  assert_eq(compare_samples(a, times([30, 31, 32])).rows[0].status, "faster")
}

///|
test "mixed time units" {
  let a = times([100, 100, 100])
  let b = "a,32,f16,gpu,0.1,ms\na,32,f16,gpu,100000,ns\na,32,f16,gpu,100,µs"
  assert_eq(compare_samples(a, b).rows[0].change_pct, Some(0.0))
}

///|
test "decimal threshold ties remain stable on both sides, even across units" {
  let old = times([1, 1, 1])
  for
    (value, status) in [
      ("1050", "stable"),
      ("950", "stable"),
      ("1050.001", "slower"),
      ("949.999", "faster"),
    ] {
    let sample = "a,32,f16,gpu,\{value},ns\n"
    let report = compare_samples(old, sample + sample + sample)
    assert_eq(report.rows[0].status, status)
    assert_eq(report.regressions, if status == "slower" { 1 } else { 0 })
  }
}

///|
test "zero threshold still detects a representable change" {
  let run = fn(t : String) raise {
    let text = "op,shape,dtype,device,time,unit\nx,1,f16,gpu,\{t},us"
    guard @kernel_delta.parse_csv(text) is Ok(r) else { fail("bad CSV") }
    r
  }
  guard @kernel_delta.compare(
      run("1"),
      run("1.0000000000000002"),
      threshold_pct=0.0,
      min_samples=1,
    )
    is Ok(report) else {
    fail("compare failed")
  }
  assert_eq(report.regressions, 1)
}
