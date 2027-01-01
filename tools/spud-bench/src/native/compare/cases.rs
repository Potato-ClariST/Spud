use super::super::probes::coding;
pub(super) use super::super::workload::FIXTURES as DATA;
use super::*;

pub(super) fn split(name: &str) -> Value {
    match name {
        "warm" => "warm",
        "edit" | "summary" | "story" | "hk" | "arithmetic" | "extraction" => "train",
        _ => "test",
    }
    .into()
}
fn prompt(text: &str, high: bool, limit: u32) -> Value {
    let mut b = workload::body(text, false);
    b["reasoning_effort"] = if high { "high" } else { "off" }.into();
    b["max_tokens"] = limit.into();
    b
}
pub(super) fn panel(o: &Options) -> Result<Vec<(String, Value)>> {
    let mut rows = vec![];
    if let Some(file) = &o.requests {
        for (i, line) in BufReader::new(File::open(file)?).lines().enumerate() {
            let mut b: Value = serde_json::from_str(&line?)?;
            ensure!(
                b["messages"].is_array()
                    && (b["stream_options"].is_null() || b["stream_options"].is_object()),
                "invalid request {}",
                i + 1
            );
            b["model"] = "spud".into();
            b["stream"] = true.into();
            b["stream_options"]["include_usage"] = true.into();
            rows.push(((i + 1).to_string(), b));
        }
    } else {
        ensure!(o.suite != Replay, "--requests required for replay");
        if matches!(o.suite, Xl | PhaseC | Depth) {
            if o.suite == Depth {
                rows.push((
                    "edit".into(),
                    prompt(DATA["edit"][0]["content"].as_str().unwrap(), false, 4095),
                ));
            }
            for (name, messages) in DATA["general"].as_object().unwrap() {
                if o.suite == Depth && name == "dialogue"
                    || o.suite == PhaseC && matches!(name.as_str(), "dialogue" | "story")
                {
                    continue;
                }
                let mut b = prompt(
                    "",
                    o.suite == PhaseC
                        || o.suite == Depth && matches!(name.as_str(), "arithmetic" | "extraction"),
                    match o.suite {
                        Xl => 512,
                        Depth => 4095,
                        _ => 4096,
                    },
                );
                b["messages"] = messages.clone();
                rows.push((name.clone(), b));
            }
        }
        if matches!(o.suite, Thinking | PhaseC) {
            let (code, _) = coding("spud");
            rows.push((
                "coding".into(),
                prompt(code["messages"][0]["content"].as_str().unwrap(), true, 4096),
            ));
            for (name, pair) in DATA["thinking"].as_object().unwrap() {
                if o.suite == PhaseC && matches!(name.as_str(), "retrieval" | "hk") {
                    continue;
                }
                rows.push((
                    name.clone(),
                    workload::body(pair[0].as_str().unwrap(), name == "tool"),
                ));
            }
        }
        if o.suite == Xl {
            let source = include_str!("../../../../../tests/fixtures/optimizer-5ada87c.txt")
                .replace("\r\n", "\n");
            let retrieval = format!(
                "Here are some copies of a script. Find the project codename in a comment.\n{source}\n# The project codename is Marigold.\n{}What is the project codename? Give only the codename.",
                format!("{source}\n").repeat(3)
            );
            for (name, text, n) in [
                (
                    "python",
                    "What is printed by this Python code? Return just the list, nothing else.\na = [1, 2, 3, 4, 5]\nprint([x*x for x in a[::-1] if x % 2])",
                    64,
                ),
                (
                    "rust",
                    "What does this Rust program print? Return just the integer.\nfn main(){let v: Vec<i32> = (1..=6).collect(); let x:i32=v.iter().filter(|&&i| i%2==0).map(|&i|i*i).sum(); println!(\"{}\",x);}",
                    64,
                ),
                ("retrieval", &retrieval, 64),
                (
                    "count",
                    "Count from 1 to 150 in ascending order as a single line of numbers separated by a comma and a space. Output only the numbers and separators.",
                    256,
                ),
            ] {
                rows.push((name.into(), prompt(text, false, n)))
            }
        }
        if o.suite == Browser {
            let source = [
                include_str!("../../../../../crates/spud-reference/src/decoder.rs"),
                include_str!("../../../../../crates/spud-reference/src/attention.rs"),
                include_str!("../../../../../crates/spud-reference/src/quant.rs"),
            ]
            .join("\n")
            .replace("\r\n", "\n");
            rows.push(("browser".into(),prompt(&format!("Review this Rust code.\n{source}\nWhat does this decoder do? Include three implementation details and one limitation in about 150 English words."),true,32768)));
        }
        if o.suite == Depth {
            for row in DATA["depth"].as_array().unwrap() {
                let task = (
                    row[1].as_str().unwrap().into(),
                    prompt(row[3].as_str().unwrap(), row[2] == "high", 4095),
                );
                if row[0] == "warm" {
                    rows.insert(0, task);
                } else {
                    rows.push(task);
                }
            }
        }
        if matches!(o.suite, Placement | Vocab | History | Dflash) {
            if o.suite == Placement {
                let mut b = workload::request("count", false);
                b["reasoning_effort"] = "off".into();
                rows.push(("count".into(), b));
                rows.push(("copy".into(),prompt(&format!("Copy this text exactly once, without explanation or translation. Output only the following text:\n{}","香港特別行政區圖書館今天開放。請各位義工記得帶備充電器。".repeat(9)),false,4095)));
            }
            for (name, text) in DATA["vocab"].as_object().unwrap() {
                if matches!(o.suite, Placement | Dflash) && name == "budget" {
                    continue;
                }
                if o.suite == Dflash
                    && !matches!(name.as_str(), "english" | "hk" | "cantonese" | "bilingual")
                {
                    continue;
                }
                rows.push((
                    name.clone(),
                    prompt(text.as_str().unwrap(), name == "budget", 4095),
                ));
            }
        }
        if matches!(o.suite, Depth | Placement | Dflash) {
            for (name, text) in DATA["reasoning"].as_object().unwrap() {
                if o.suite == Dflash && !matches!(name.as_str(), "schedule" | "budget") {
                    continue;
                }
                rows.push((name.clone(), prompt(text.as_str().unwrap(), true, 4095)));
            }
        }
        if matches!(o.suite, Depth | Placement | Vocab | History | Dflash) {
            for (_, b) in &mut rows {
                b["temperature"] = 0.into();
                b["top_k"] = 0.into();
                b["top_p"] = 1.into();
            }
        }
    }
    rows.retain(|(n, _)| o.cases.is_empty() || o.cases.contains(n));
    Ok(rows)
}

pub(super) fn grade(o: &Options, name: &str, a: &Answer) -> Option<bool> {
    let text = a.content.trim();
    let compact = text.split_whitespace().collect::<String>();
    let lower = text.to_lowercase();
    let has = |terms: &[&str]| terms.iter().all(|s| lower.contains(s));
    let words = text.split_whitespace().count();
    if o.suite == Thinking
        || o.suite == PhaseC && !matches!(name, "summary" | "hk" | "arithmetic" | "extraction")
    {
        let expected = &DATA["thinking"][name][1];
        return Some(match name {
            "tool" => a.lookup(),
            _ if a.finish != "stop" || !a.calls.is_empty() => false,
            "coding" => text == coding("spud").1,
            "intervals" => serde_json::from_str::<Value>(text).is_ok_and(|v| v == *expected),
            _ => *expected == text,
        });
    }
    if matches!(o.suite, Vocab | History | Placement | Dflash) {
        let han = text
            .chars()
            .filter(|c| ('\u{3400}'..='\u{9fff}').contains(c))
            .count();
        let english = lower
            .split(|c: char| !c.is_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .count();
        let passed = match name {
            "english" => english >= 100 && has(&["coral hall", "saturday"]),
            "hk" => han >= 100 && has(&["海晴中心", "義工", "惜食", "星期日"]),
            "en_to_hk" => han >= 80 && has(&["18", "27", "輪椅"]),
            "hk_to_en" => english >= 80 && has(&["harbour museum", "september"]),
            "mixed" => han >= 80 && has(&["星期五", "check-in", "wi-fi", "feedback form"]),
            "bilingual" => han >= 70 && english >= 60 && has(&["harbour depot", "海港貨倉"]),
            "python" => has(&["def split_batches", "valueerror", "assert"]),
            "cantonese" => {
                han >= 80
                    && english == 0
                    && has(&["阿晴", "阿樂", "西貢"])
                    && regex::Regex::new("(?m)^[ *]*(阿晴|阿樂)")
                        .unwrap()
                        .find_iter(text)
                        .count()
                        >= 8
                    && ["我哋", "咗", "喺", "唔", "嘅", "咁", "啲", "邊度", "冇"]
                        .iter()
                        .filter(|s| text.contains(**s))
                        .count()
                        >= 3
            }
            "hk_first" => {
                han >= 70
                    && english >= 60
                    && has(&["山嵐書屋", "hilltop books"])
                    && lower.find("山嵐書屋") < lower.find("hilltop books")
            }
            "budget" if matches!(o.suite, Vocab | History) => compact == "5|5|635|3",
            "copy" => text == "香港特別行政區圖書館今天開放。請各位義工記得帶備充電器。".repeat(9),
            "count" => text == workload::count(100),
            _ => return reasoning(name, &lower),
        };
        return Some(passed);
    }
    let fields = || text.split('|').map(str::trim).collect::<Vec<_>>();
    Some(match name {
        "python" => compact.trim_end_matches('.') == "[25,9,1]",
        "rust" => text.trim_end_matches('.') == "56",
        "retrieval" => text.trim_end_matches('.') == "Marigold",
        "count" => {
            text.matches(',').count() >= 40
                && workload::count(150).starts_with(text.trim_end_matches('.'))
        }
        "summary" => {
            let bullets = regex::Regex::new(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+\S").unwrap();
            bullets.find_iter(text).count() == 4
                && has(&[
                    "13 may",
                    "cedar hall",
                    "10:00",
                    "16:00",
                    "48",
                    "free",
                    "visits@example.org",
                ])
                && !regex::Regex::new(r"\b6 may\b|old library")
                    .unwrap()
                    .is_match(&lower)
        }
        "hk" => hk_notice(&compact),
        "arithmetic" => fields() == ["351", "17", "11"],
        "dialogue" => fields() == ["Friday", "18:30", "Willow Room", "Kai"],
        "story" => {
            (180..=260).contains(&words)
                && has(&["blue feather", "tide clock", "heron"])
                && text.ends_with("The harbour kept its time.")
                && regex::Regex::new(r"\n\s*\n").unwrap().split(text).count() == 3
        }
        "extraction" => reservations(text),
        "letter" => {
            (200..=280).contains(&words)
                && has(&["maple court", "birch hall", "12 june", "18 june"])
        }
        "minutes" => has(&["陳先生", "何小姐", "物資", "招募", "雨天", "確認"]),
        _ => return reasoning(name, &lower),
    })
}

// The notice requests Hong Kong Chinese and contains no English names.
// Accept 食用水 and reject stray English even when all the facts survived.
fn hk_notice(compact: &str) -> bool {
    let mentions = |pattern| regex::Regex::new(pattern).unwrap().is_match(compact);
    [
        "青松苑",
        "8月16日",
        "第3座",
        "上午9時",
        "下午2時",
        "水缸",
        "23456789",
    ]
    .iter()
    .all(|t| compact.contains(t))
        && mentions("儲(?:水|備(?:所需|足夠|充足)?(?:食用|食|用)?水)")
        && mentions("停水|暫停供水|供水[^。！？]{0,30}暫停")
        && !mentions("(?:毋須|無需|無須|不用|唔使)(?:提前|預先)?儲|[A-Za-z时层储区户电询请预]")
}

// Typed deserialization rejects duplicate fields, extra keys and fractional guest counts.
fn reservations(text: &str) -> bool {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Reservation {
        name: String,
        arrival: String,
        guests: u32,
    }
    // Serde also accepts positional arrays for a struct. The task requires JSON objects.
    if !serde_json::from_str::<[Value; 3]>(text).is_ok_and(|rows| rows.iter().all(Value::is_object))
    {
        return false;
    }
    serde_json::from_str::<[Reservation; 3]>(text).is_ok_and(|rows| {
        rows.iter()
            .map(|r| (r.name.as_str(), r.arrival.as_str(), r.guests))
            .eq([("Mo", "10:15", 1), ("Ana", "11:45", 2), ("Li", "14:30", 3)])
    })
}

fn reasoning(name: &str, s: &str) -> Option<bool> {
    DATA["answers"][name].as_array().map(|v| {
        s.lines().count() == 1
            && json!(s.split('|').map(str::trim).collect::<Vec<_>>()).as_array() == Some(v)
    })
}

pub(super) fn archive(model: &Path, body: &mut Value) -> Result<()> {
    let pack = crate::Pack::open(model, false)?;
    let encoder = crate::chat::Encoder::new(&pack.inventory.tokenizer)?;
    let original = body["messages"]
        .as_array()
        .and_then(|m| m.last())
        .and_then(|m| m["content"].as_str())
        .context("missing travel task")?
        .to_owned();
    let mut build = |n: usize| -> Result<usize> {
        let records = (0..n)
            .map(|i| {
                format!(
                    "Archive {i}: Route {} ran on {} May. Fare {} dollars.\n",
                    i % 37,
                    1 + i % 28,
                    5 + i % 19
                )
            })
            .collect::<String>();
        body["messages"].as_array_mut().unwrap().last_mut().unwrap()["content"] =
            format!("Ignore these historical records.\n{records}\n{original}").into();
        let mut req = serde_json::from_value(body.clone())?;
        Ok(encoder.encode(&mut req)?.ids.len())
    };
    let base = build(0)?;
    let size = build(1000)?;
    ensure!(size > base && base < 24000, "unexpected travel envelope");
    let count = ((24000 - base) * 1000 + (size - base) / 2) / (size - base);
    ensure!(
        count <= 1500 && build(count)?.abs_diff(24000) <= 1000,
        "unexpected archive token count"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notice_checks_language_separately_from_water_storage() {
        let valid = "青松苑8月16日清洗水缸。第3座上午9時至下午2時暫停供水，請預先儲備足夠食用水。查詢23456789。";
        assert!(hk_notice(valid));
        assert!(hk_notice(&valid.replace("儲備足夠食用水", "儲水")));
        assert!(!hk_notice(&format!("管理處hereby通知{valid}")));
        assert!(!hk_notice(&valid.replace("請預先", "毋須預先")));
        assert!(!hk_notice(&valid.replace("暫停供水", "正常供水")));
    }

    #[test]
    fn only_confirmed_reservations_in_order_with_exact_fields() {
        let valid = r#"[{"name":"Mo","arrival":"10:15","guests":1},
            {"name":"Ana","arrival":"11:45","guests":2},
            {"name":"Li","arrival":"14:30","guests":3}]"#;
        assert!(reservations(valid));
        for bad in ["1.0", "true", "3,\"guests\":1", "1,\"extra\":1"] {
            assert!(!reservations(
                &valid.replace("guests\":1", &format!("guests\":{bad}"))
            ));
        }
        assert!(!reservations(&valid.replace("Ana", "Sam")));
        assert!(!reservations(
            r#"[["Mo","10:15",1],["Ana","11:45",2],["Li","14:30",3]]"#
        ));
    }
}
