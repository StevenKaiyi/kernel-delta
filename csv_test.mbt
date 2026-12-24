///|
test "decimal, nanosecond, BOM and quotes" {
  let s = "\u{FEFF}op,shape,dtype,device,time,unit\r\n\"mat\"\"mul\",\"1,4\",f32,gpu,100000,ns\r\n"
  guard @kernel_delta.parse_csv(s) is Ok(run) else { fail("csv failed") }
  let key : @kernel_delta.CaseKey = {
    op: "mat\"mul",
    shape: "1,4",
    dtype: "f32",
    device: "gpu",
  }
  assert_eq(run.samples[key], [100.0])
}

///|
test "invalid latencies and unknown units" {
  for
    suffix in [
      "0,ms", "-1,ns", "1,day", "NaN,s", "1e309,us", "1e305,s", "1,", "1", "\"1,us",
    ] {
    let s = "op,shape,dtype,device,time,unit\nfoo,4,f16,cuda," + suffix
    assert_true(@kernel_delta.parse_csv(s) is Err(_))
  }
}

///|
test "header with no body" {
  assert_true(
    @kernel_delta.parse_csv("op,shape,dtype,device,time,unit") is Err(_),
  )
}
