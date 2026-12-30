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

///|
test "same square shape, distinct layouts and absent layout remain separate" {
  let trace =
    #|{"deviceProperties":[{"id":0,"name":"TEST"}],"traceEvents":[
    #|{"cat":"cpu_op","ph":"X","name":"x","args":{"External id":1,"Input Dims":[[2,2]],"Input type":["float"],"Input Strides":[[2,1]]}},
    #|{"cat":"cpu_op","ph":"X","name":"x","args":{"External id":2,"Input Dims":[[2,2]],"Input type":["float"],"Input Strides":[[1,2]]}},
    #|{"cat":"cpu_op","ph":"X","name":"x","args":{"External id":3,"Input Dims":[[2,2]],"Input type":["float"]}},
    #|{"cat":"kernel","ph":"X","dur":5,"args":{"External id":1,"device":0}},
    #|{"cat":"kernel","ph":"X","dur":7,"args":{"External id":2,"device":0}},
    #|{"cat":"kernel","ph":"X","dur":9,"args":{"External id":3,"device":0}}]}
  guard @kernel_delta.parse_trace(trace) is Ok(run) else { fail("invalid run") }
  assert_eq(run.samples.length(), 3)
  for key, values in run.samples {
    match key.shape {
      "[[2,2]] strides=[[2,1]]" => assert_eq(values, [5.0])
      "[[2,2]] strides=[[1,2]]" => assert_eq(values, [7.0])
      "[[2,2]]" => assert_eq(values, [9.0])
      other => fail(other)
    }
  }
}

///|
test "absent, null, and empty strides share a group but never match known strides" {
  let parse = fn(suffix : String) raise {
    let text =
      #|{"deviceProperties":[{"id":0,"name":"TEST"}],"traceEvents":[
      #|{"cat":"cpu_op","ph":"X","name":"x","args":{"External id":1,
      $|"Input Dims":[[2,2]],"Input type":["float"]\{suffix}}},
      #|{"cat":"kernel","ph":"X","dur":10,"args":{"External id":1,"device":0}}]}
    guard @kernel_delta.parse_run(text) is Ok(run) else {
      fail("invalid trace")
    }
    run
  }
  let known = parse(",\"Input Strides\":[[2,1]]")
  let absent = parse("")
  for suffix in ["", ",\"Input Strides\":null", ",\"Input Strides\":[]"] {
    let unknown = parse(suffix)
    guard @kernel_delta.compare(absent, unknown, min_samples=1) is Ok(same) else {
      fail("could not compare unknown layouts")
    }
    assert_eq(same.matched, 1)
    assert_eq(same.rows[0].status, "stable")
    guard @kernel_delta.compare(known, unknown, min_samples=1) is Ok(mixed) else {
      fail("could not compare mixed layouts")
    }
    assert_eq(mixed.matched, 0)
    assert_eq(mixed.rows.length(), 2)
    for row in mixed.rows {
      assert_true(row.change_pct is None)
    }
  }
}

///|
test "do not silently align a truncated stride list with several inputs" {
  let trace =
    #|{"deviceProperties":[{"id":0,"name":"TEST"}],"traceEvents":[
    #|{"cat":"cpu_op","ph":"X","name":"x","args":{"External id":1,"Input Dims":[[2],[3]],"Input type":["float","float"],"Input Strides":[[1]]}},
    #|{"cat":"kernel","ph":"X","dur":5,"args":{"External id":1,"device":0}}]}
  guard @kernel_delta.parse_trace(trace) is Err(message) else {
    fail("mismatch went undetected")
  }
  assert_true(message.contains("Input Strides"))
}

///|
test "a CPU event missing shape metadata cannot silently donate its GPU time" {
  let complete =
    #|{"cat":"cpu_op","ph":"X","name":"x","args":{"External id":7,"Input Dims":[[3]],"Input type":["float"]}}
  let partial =
    #|{"cat":"cpu_op","ph":"X","name":"y","args":{"External id":"7"}}
  for (first, second) in [(complete, partial), (partial, complete)] {
    let trace =
      #|{"deviceProperties":[{"id":0,"name":"GPU"}],"traceEvents":[
      $|\{first},\{second},
      #|{"cat":"kernel","ph":"X","args":{"External id":7,"device":0},"dur":20}]}
    guard @kernel_delta.parse_trace(trace) is Err(message) else {
      fail("a duplicate id was accepted")
    }
    assert_true(message.contains("ambiguous CPU External id"))
  }
}

///|
test "one device id may repeat but cannot identify different GPUs" {
  let trace = fn(name : String) {
    let data =
      $|{"deviceProperties":[{"id":0,"name":"A"},{"id":"0","name":"\{name}"}],
      #|"traceEvents":[{"cat":"cpu_op","ph":"X","name":"x","args":{"External id":1,"Input Dims":[[3]],"Input type":["float"]}},
      #|{"cat":"kernel","ph":"X","dur":1,"args":{"External id":1,"device":0}}]}
    @kernel_delta.parse_trace(data)
  }
  assert_true(trace("A") is Ok(_))
  guard trace("B") is Err(message) else { fail("conflicting devices") }
  assert_true(message.contains("ambiguous device id"))
}
