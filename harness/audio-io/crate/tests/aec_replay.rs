use livecode_voice::aec::{Processor, Settings, BLOCK};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};
fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "livecode-aec-{name}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}
fn fixture(dir: &std::path::Path, muted: bool) {
    let mut apm = Processor::new(Settings::default(), Some(dir)).unwrap();
    let mut seed = 17_u32;
    let mut previous = [0.0; BLOCK];
    for n in 0..220 {
        let mut reference = [0.0; BLOCK];
        for value in &mut reference {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *value = (seed as i32 as f32 / i32::MAX as f32) * 0.1;
        }
        apm.render(&reference, 50.0).unwrap();
        let mut output = [0.0; BLOCK];
        let stats = apm.capture(&previous, &mut output, 50, muted, 0).unwrap();
        if n == 99 {
            let stats = stats.unwrap();
            assert_eq!(stats.at, 1.0);
            assert_eq!(stats.delay_hint_ms, 50);
            assert!(stats.enabled);
            assert!(stats.residual_echo_likelihood.is_some());
        }
        previous = reference.map(|v| v * 0.7);
    }
}
#[test]
fn recorded_call_order_replays_bit_exactly_and_refuses_overwrite() {
    let dir = temp("source");
    let replay = temp("replay");
    fixture(&dir, false);
    let output = Command::new(env!("CARGO_BIN_EXE_aec_replay"))
        .arg(&dir)
        .arg(&replay)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        fs::read(dir.join("user_processed.pcm")).unwrap(),
        fs::read(replay.join("user_processed.pcm")).unwrap()
    );
    assert_eq!(
        fs::metadata(dir.join("user_raw.pcm")).unwrap().len(),
        220 * BLOCK as u64 * 2
    );
    assert_eq!(
        fs::metadata(dir.join("render_ref.f32")).unwrap().len(),
        220 * BLOCK as u64 * 4
    );
    assert!(Processor::new(Settings::default(), Some(&dir)).is_err());
    fs::remove_dir_all(dir).unwrap();
    fs::remove_dir_all(replay).unwrap();
}
#[test]
fn mute_zeros_both_mic_tracks_and_marks_replay_limit() {
    let dir = temp("muted");
    let replay = temp("muted-replay");
    fixture(&dir, true);
    for file in ["user_raw.pcm", "user_raw.f32", "user_processed.pcm"] {
        assert!(
            fs::read(dir.join(file)).unwrap().iter().all(|b| *b == 0),
            "{file}"
        );
    }
    let result = Command::new(env!("CARGO_BIN_EXE_aec_replay"))
        .arg(&dir)
        .arg(&replay)
        .output()
        .unwrap();
    assert!(result.status.success());
    let report: serde_json::Value =
        serde_json::from_slice(&fs::read(replay.join("replay.json")).unwrap()).unwrap();
    assert_eq!(report["exactInputAvailable"], false);
    fs::remove_dir_all(dir).unwrap();
    fs::remove_dir_all(replay).unwrap();
}
#[test]
fn corrupt_or_unfinished_trace_cannot_look_like_a_valid_replay() {
    let dir = temp("corrupt");
    let replay = temp("corrupt-replay");
    fixture(&dir, false);
    fs::write(
        dir.join("aec_complete.json"),
        r#"{"captureBlocks":220,"renderBlocks":220,"droppedEvents":1}"#,
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_aec_replay"))
        .arg(&dir)
        .arg(&replay)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(!replay.exists());
    fs::remove_file(dir.join("aec_complete.json")).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_aec_replay"))
        .arg(&dir)
        .arg(&replay)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(!replay.exists());
    fs::remove_dir_all(dir).unwrap();
}
#[test]
fn headphone_bypass_preserves_signal_and_strictly_validates_settings() {
    let settings = Settings {
        mode: "off".into(),
        ..Settings::default()
    };
    let mut processor = Processor::new(settings, None).unwrap();
    let input = [0.123; BLOCK];
    let mut output = [0.0; BLOCK];
    processor
        .capture(&input, &mut output, 50, false, 0)
        .unwrap();
    assert_eq!(output, input);
    for bad in [
        Settings {
            delay_ms: 501,
            ..Settings::default()
        },
        Settings {
            mode: "typo".into(),
            ..Settings::default()
        },
        Settings {
            delay_mode: "invalid".into(),
            ..Settings::default()
        },
    ] {
        assert!(bad.validate().is_err());
    }
}
