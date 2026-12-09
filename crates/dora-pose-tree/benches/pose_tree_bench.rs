use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use dora_pose_tree::{FrameId, Pose3, PoseTree, PoseTreeConfig, QueryMode, QueryOptions};

const T0_NS: i64 = 1_700_000_000_000_000_000;
const STEP_50HZ_NS: i64 = 20_000_000;
const STEP_100HZ_NS: i64 = 10_000_000;

fn setup_tree() -> (PoseTree, FrameId, FrameId, FrameId, FrameId, i64) {
    let tree = PoseTree::new(PoseTreeConfig::default());
    let map = tree.find_or_create_frame("map").unwrap();
    let odom = tree.find_or_create_frame("odom").unwrap();
    let base = tree.find_or_create_frame("base_footprint").unwrap();
    let arm = tree.find_or_create_frame("arm_base").unwrap();
    let ee = tree.find_or_create_frame("ee_link").unwrap();
    let wrist_opt = tree.find_or_create_frame("wrist_d405_optical").unwrap();

    tree.set_static(
        base,
        arm,
        Pose3::from_xyz_rpy([0.16, 0.0, 0.24], [0.0, 0.0, 0.0]).unwrap(),
    )
    .unwrap();
    tree.set_static(
        ee,
        wrist_opt,
        Pose3::from_xyz_rpy_deg([-0.10, 0.0, 0.05], [0.0, 20.0, 0.0])
            .unwrap()
            .compose(&Pose3::BODY_TO_OPTICAL),
    )
    .unwrap();

    for i in 0..512_i64 {
        let t_50 = T0_NS + i * STEP_50HZ_NS;
        let phase = (i as f64) * 0.02;
        tree.set(
            map,
            odom,
            t_50,
            Pose3::from_xyz_rpy([0.05 * phase, -0.02 * phase, 0.0], [0.0, 0.0, 0.03 * phase])
                .unwrap(),
        )
        .unwrap();
        tree.set(
            odom,
            base,
            t_50,
            Pose3::from_xyz_rpy(
                [0.4 * phase, 0.1 * phase.sin(), 0.0],
                [0.0, 0.0, 0.2 * phase],
            )
            .unwrap(),
        )
        .unwrap();

        let t_100 = T0_NS + i * STEP_100HZ_NS;
        let p_arm = (i as f64) * 0.01;
        tree.set(
            arm,
            ee,
            t_100,
            Pose3::from_xyz_rpy(
                [0.35 + 0.05 * p_arm, -0.05, 0.28],
                [0.05 * p_arm, 0.35, -0.15 + 0.1 * p_arm],
            )
            .unwrap(),
        )
        .unwrap();
    }

    // Mid-interval query timestamp inside both 50 Hz and 100 Hz windows.
    let query_stamp_ns = T0_NS + 250 * STEP_100HZ_NS + 3_500_000;
    (tree, map, odom, base, wrist_opt, query_stamp_ns)
}

fn bench_pose_tree(c: &mut Criterion) {
    let (tree, map, odom, base, wrist_opt, query_stamp_ns) = setup_tree();
    let opts = QueryOptions {
        mode: QueryMode::Interpolate,
        max_extrapolation_ns: None,
    };

    c.bench_function("get_1_hop_interpolate", |b| {
        b.iter(|| {
            black_box(
                tree.get(
                    black_box(odom),
                    black_box(base),
                    black_box(query_stamp_ns),
                    black_box(opts),
                )
                .unwrap(),
            )
        });
    });

    c.bench_function("get_5_hop_interpolate", |b| {
        b.iter(|| {
            black_box(
                tree.get(
                    black_box(map),
                    black_box(wrist_opt),
                    black_box(query_stamp_ns),
                    black_box(opts),
                )
                .unwrap(),
            )
        });
    });

    let mut points = vec![[0.12_f64, -0.05_f64, 0.85_f64]; 100_000];
    let mut group = c.benchmark_group("batch_transform");
    group.throughput(Throughput::Elements(points.len() as u64));
    group.bench_function("transform_points_f64_100k", |b| {
        b.iter(|| {
            tree.transform_points_f64(
                black_box(map),
                black_box(wrist_opt),
                black_box(query_stamp_ns),
                black_box(opts),
                black_box(&mut points),
            )
            .unwrap();
        });
    });
    group.finish();
}

criterion_group!(benches, bench_pose_tree);
criterion_main!(benches);
