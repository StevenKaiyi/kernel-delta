///|
/// Small JSON boundary so callers don't have to know MoonBit's value layout.
fn failure(message : String) -> String {
  let doc : Json = { "error": Json::string(message) }
  doc.stringify()
}

///|
#export_name("analyze")
pub fn analyze(
  old : String,
  new : String,
  threshold : Double,
  minimum : Int32,
) -> String {
  let a = match @kd.parse_run(old) {
    Ok(a) => a
    Err(msg) => return failure("baseline: " + msg)
  }
  let b = match @kd.parse_run(new) {
    Ok(b) => b
    Err(msg) => return failure("candidate: " + msg)
  }
  match @kd.compare(a, b, threshold_pct=threshold, min_samples=minimum) {
    Ok(r) => @json.to_json(r).stringify()
    Err(msg) => failure(msg)
  }
}
