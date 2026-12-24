///|
/// A case is intentionally independent of its runtime measurement and order.
#derive(Eq, Hash, Compare, ToJson)
pub(all) struct CaseKey {
  op : String
  shape : String
  dtype : String
  device : String
}

///|
pub(all) struct Run {
  samples : Map[CaseKey, Array[Double]]
  format : String
  ignored_kernels : Int32
}

///|
/// Parse a single record. Quoted fields may contain commas or doubled quotes.
/// Record separators inside fields are deliberately unsupported.
fn fields(line : String) -> Result[Array[String], String] {
  let out = []
  let mut part = StringBuilder()
  let mut quoted = false
  let mut closed = false
  for ch in line {
    if quoted {
      if ch == '"' {
        quoted = false
        closed = true
      } else {
        part.write_char(ch)
      }
    } else if ch == ',' {
      out.push(part.to_string().trim().to_owned())
      part = StringBuilder()
      closed = false
    } else if ch == '"' && (closed || part.is_empty()) {
      if closed {
        part.write_char('"')
      }
      quoted = true
      closed = false
    } else if closed || ch == '"' {
      return Err("unexpected character around quote")
    } else {
      part.write_char(ch)
    }
  }
  if quoted {
    return Err("unclosed quoted field")
  }
  out.push(part.to_string().trim().to_owned())
  Ok(out)
}

///|
fn as_number(value : String) -> Double? {
  let parsed = @json.parse(value) catch { _ => return None }
  match parsed {
    Number(n, ..) if n.is_finite() => Some(n)
    _ => None
  }
}

///|
pub fn parse_csv(text : String) -> Result[Run, String] {
  let samples : Map[CaseKey, Array[Double]] = Map([])
  let mut header = false
  let mut line_number = 0
  for raw in text.trim_start(chars="\u{FEFF}").split("\n") {
    line_number += 1
    let line = raw.trim().to_owned()
    if line.is_empty() {
      continue
    }
    let prefix = "line \{line_number}: "
    let row = match fields(line) {
      Err(msg) => return Err(prefix + msg)
      Ok(values) => values
    }
    if !header {
      if row != ["op", "shape", "dtype", "device", "time", "unit"] {
        return Err(prefix + "expected op,shape,dtype,device,time,unit")
      }
      header = true
      continue
    }
    guard row.length() == 6 else { return Err(prefix + "expected 6 fields") }
    for field in row {
      if field.is_empty() {
        return Err(prefix + "empty field")
      }
    }
    let scale = match row[5] {
      "ns" => 0.001
      "us" | "µs" | "μs" => 1.0
      "ms" => 1000.0
      "s" => 1000000.0
      _ => return Err(prefix + "unknown time unit")
    }
    guard as_number(row[4]) is Some(t) else {
      return Err(prefix + "invalid time")
    }
    let us = t * scale
    guard us.is_finite() && us > 0.0 else {
      return Err(prefix + "time must be positive and finite")
    }
    let key : CaseKey = {
      op: row[0],
      shape: row[1],
      dtype: row[2],
      device: row[3],
    }
    samples.get_or_init(key, fn() { [] }).push(us)
  }
  if samples.is_empty() {
    return Err("no CSV measurements")
  }
  Ok({ samples, format: "csv", ignored_kernels: 0, })
}
