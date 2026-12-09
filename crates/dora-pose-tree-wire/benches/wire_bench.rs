use std::hint::black_box;
use std::time::{Duration, Instant};

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use dora_pose_tree::{FrameKey, Pose3, PoseTree, PoseTreeConfig};
use dora_pose_tree_wire::{
    apply_wire_bytes, encode_dynamic_batch, encode_manifest, encoded_size, PacketKind,
    TfFrameEntry, TfWireSample,
};

const SAMPLES_PER_BATCH: usize = 100;
const CHUNK_PACKETS: usize = 1024;
const PACKET_BYTES: usize = encoded_size(PacketKind::DynamicBatch, SAMPLES_PER_BATCH);
const PACKET_WORDS: usize = PACKET_BYTES.div_ceil(8);

fn bench_wire_apply(c: &mut Criterion) {
    let tree = PoseTree::new(PoseTreeConfig::default());
    let edge_names = [
        ("map", "odom"),
        ("odom", "base_footprint"),
        ("arm_base", "ee_link"),
        ("torso_link", "head_link"),
    ];

    let mut manifest_entries = Vec::with_capacity(edge_names.len() * 2);
    for (p, ch) in edge_names {
        manifest_entries.push(TfFrameEntry::from_name(p).unwrap());
        manifest_entries.push(TfFrameEntry::from_name(ch).unwrap());
    }
    let mut manifest_buf =
        vec![0u8; encoded_size(PacketKind::FrameManifest, manifest_entries.len())];
    encode_manifest(&manifest_entries, &mut manifest_buf).unwrap();
    apply_wire_bytes(&tree, &manifest_buf).unwrap();

    let edge_keys: Vec<(FrameKey, FrameKey)> = edge_names
        .iter()
        .map(|(p, ch)| (FrameKey::from_name(p), FrameKey::from_name(ch)))
        .collect();
    let sample_pose = Pose3::from_xyz_rpy([0.15, -0.04, 0.22], [0.02, -0.05, 0.30]).unwrap();

    let mut packet_storage = vec![[0u64; PACKET_WORDS]; CHUNK_PACKETS];
    let mut samples =
        [TfWireSample::new(edge_keys[0].0, edge_keys[0].1, 0, sample_pose); SAMPLES_PER_BATCH];
    let mut next_stamp_ns: i64 = 1_700_000_000_000_000_000;

    let mut group = c.benchmark_group("wire_codec");
    group.throughput(Throughput::Elements(SAMPLES_PER_BATCH as u64));
    group.bench_function("apply_wire_bytes_100_samples", |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            let mut remaining = iters as usize;
            while remaining > 0 {
                let chunk = remaining.min(CHUNK_PACKETS);
                for slot in &mut packet_storage[..chunk] {
                    for (idx, sample) in samples.iter_mut().enumerate() {
                        let (pk, ck) = edge_keys[idx % edge_keys.len()];
                        let step = (idx / edge_keys.len()) as i64;
                        *sample = TfWireSample::new(pk, ck, next_stamp_ns + step, sample_pose);
                    }
                    next_stamp_ns += 100;
                    let bytes = &mut bytemuck::cast_slice_mut::<u64, u8>(slot)[..PACKET_BYTES];
                    encode_dynamic_batch(&samples, bytes).unwrap();
                }

                let start = Instant::now();
                for slot in &packet_storage[..chunk] {
                    let bytes = &bytemuck::cast_slice::<u64, u8>(slot)[..PACKET_BYTES];
                    black_box(apply_wire_bytes(&tree, black_box(bytes)).unwrap());
                }
                total += start.elapsed();
                remaining -= chunk;
            }
            total
        });
    });
    group.finish();
}

criterion_group!(benches, bench_wire_apply);
criterion_main!(benches);
