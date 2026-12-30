///|
/// Extract integer identifiers without rounding JSON numbers through a 32-bit cast.
fn identifier(v : Json?) -> String? {
  match v {
    Some(Number(n, ..)) if n.is_finite() &&
      n >= 0 &&
      n <= 9007199254740991.0 &&
      n.floor() == n => Some(n.to_int64().to_string())
    Some(String(s)) if !s.is_empty() => Some(s)
    _ => None
  }
}

///|
priv struct Op {
  name : String
  shape : String
  dtype : String
}

///|
/// Kineto's External id joins host operators to device kernels, even when
/// the profiler serializes GPU events before the corresponding host events.
pub fn parse_trace(text : String) -> Result[Run, String] {
  let trace = @json.parse(text) catch { _ => return Err("invalid trace JSON") }
  guard trace is Object(root) else { return Err("expected a trace object") }
  guard root.get("traceEvents") is Some(Array(events)) else {
    return Err("traceEvents array missing")
  }
  let devices : Map[String, String] = Map([])
  if root.get("deviceProperties") is Some(Array(gpus)) {
    for gpu in gpus {
      guard gpu is Object(props) else { continue }
      guard identifier(props.get("id")) is Some(id) else { continue }
      guard props.get("name") is Some(String(name)) else { continue }
      if !name.is_empty() {
        let label = name + "#" + id
        if devices.get(id) is Some(previous) && previous != label {
          return Err("ambiguous device id: " + id)
        }
        devices[id] = label
      }
    }
  }
  let ops : Map[String, Op] = Map([])
  let seen_cpu_ids : Map[String, Bool] = Map([])
  let incomplete : Map[String, Bool] = Map([])
  for event in events {
    guard event is Object(e) else { continue }
    guard e.get("cat") is Some(String("cpu_op")) else { continue }
    guard e.get("ph") is Some(String("X")) else { continue }
    guard e.get("args") is Some(Object(args)) else { continue }
    guard identifier(args.get("External id")) is Some(id) else { continue }
    // Even a host event without shapes can own a kernel. Check uniqueness
    // before filtering metadata so event order cannot decide its owner.
    if seen_cpu_ids.contains(id) {
      return Err("ambiguous CPU External id: " + id)
    }
    seen_cpu_ids[id] = true
    guard e.get("name") is Some(String(name)) else { continue }
    guard args.get("Input Dims") is Some(Array(dims)) else { continue }
    guard args.get("Input type") is Some(Array(types)) else { continue }
    if dims.is_empty() || types.is_empty() || name.is_empty() {
      continue
    }
    // Two transposes can have identical dimensions but different iteration
    // orders. Keep the original label when no stride metadata is recorded.
    let dims_text = @json.to_json(dims).stringify()
    let shape = match args.get("Input Strides") {
      None | Some(Null) => dims_text
      Some(Array(strides)) if strides.is_empty() => dims_text
      Some(Array(strides)) if strides.length() == dims.length() =>
        dims_text + " strides=" + @json.to_json(strides).stringify()
      _ => {
        incomplete[id] = true
        dims_text
      }
    }
    ops[id] = { name, shape, dtype: @json.to_json(types).stringify(), }
  }
  let groups : Map[(String, String), Double] = Map([])
  let mut ignored = 0
  for event in events {
    guard event is Object(e) else { continue }
    guard e.get("cat") is Some(String("kernel")) else { continue }
    ignored += 1
    guard e.get("ph") is Some(String("X")) else { continue }
    guard e.get("args") is Some(Object(args)) else { continue }
    guard identifier(args.get("External id")) is Some(id) else { continue }
    guard ops.contains(id) else { continue }
    guard identifier(args.get("device")) is Some(device_id) else { continue }
    guard devices.get(device_id) is Some(device) else { continue }
    if incomplete.contains(id) {
      return Err("invalid Input Strides at External id " + id)
    }
    guard e.get("dur") is Some(Number(us, ..)) && us > 0.0 && us.is_finite() else {
      return Err("invalid kernel duration at External id " + id)
    }
    let group = (id, device)
    let total = groups.get_or_default(group, 0.0) + us
    if !total.is_finite() {
      return Err("duration overflow")
    }
    groups[group] = total
    ignored -= 1
  }
  if groups.is_empty() {
    return Err(
      "no attributable GPU kernels: check CUDA capture, deviceProperties, External id and record_shapes=True",
    )
  }
  let samples : Map[CaseKey, Array[Double]] = Map([])
  for group, total in groups {
    let (id, device) = group
    let op = ops[id]
    let key : CaseKey = {
      op: op.name,
      shape: op.shape,
      dtype: op.dtype,
      device,
    }
    samples.get_or_init(key, fn() { [] }).push(total)
  }
  Ok({ samples, format: "kineto", ignored_kernels: ignored, })
}

///|
pub fn parse_run(input : String) -> Result[Run, String] {
  let text = input.trim_start(chars="\u{FEFF} \n\t\r").to_owned()
  if text.has_prefix("{") {
    parse_trace(text)
  } else {
    parse_csv(text)
  }
}
