///|
test "GPU order, multiple launches per op, mixed id encoding, orphaned kernel" {
  let trace =
    #|{"deviceProperties":[{"id":0,"name":"TEST"}],"traceEvents":[
    #|{"cat":"kernel","ph":"X","dur":2,"args":{"External id":"9","device":0}},
    #|{"cat":"kernel","ph":"X","dur":4.5,"args":{"External id":9,"device":0}},
    #|{"cat":"kernel","ph":"X","dur":333,"args":{"External id":12,"device":0}},
    #|{"cat":"cpu_op","ph":"X","dur":999,"name":"aten::foo","args":{
    #|"External id":9,"Input Dims":[[2,8]],"Input type":["float"]}}]}
  guard @kernel_delta.parse_run(trace) is Ok(run) else { fail("trace failed") }
  assert_eq(run.ignored_kernels, 1)
  let key : @kernel_delta.CaseKey = {
    op: "aten::foo",
    shape: "[[2,8]]",
    dtype: "[\"float\"]",
    device: "TEST#0",
  }
  assert_eq(run.samples[key], [6.5])
}

///|
test "never substitute CPU time for missing GPU data" {
  let trace =
    #|{"traceEvents":[{"cat":"cpu_op","ph":"X","dur":77,"name":"add","args":{
    #|"External id":1,"Input Dims":[[2]],"Input type":["float"]}}]}
  assert_true(@kernel_delta.parse_trace(trace) is Err(_))
}

///|
test "conflicting CPU event ids invalidate attribution" {
  let trace =
    #|{"traceEvents":[
    #|{"cat":"cpu_op","ph":"X","name":"a","args":{"External id":2,"Input Dims":[[1]],"Input type":["int"]}},
    #|{"cat":"cpu_op","ph":"X","name":"b","args":{"External id":2,"Input Dims":[[1]],"Input type":["int"]}}]}
  guard @kernel_delta.parse_trace(trace) is Err(message) else {
    fail("duplicate accepted")
  }
  assert_true(message.contains("ambiguous"))
}
