use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use dora_pose_tree::{
    FrameKey, Pose3, PoseTree, PoseTreeConfig, QueryMode, QueryOptions, MAX_FRAME_NAME_LEN,
};

struct CountingAllocator;

static COUNTING_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[test]
fn test_zero_heap_allocations_on_hot_path() {
    let tree = PoseTree::new(PoseTreeConfig::default());

    let map = tree.find_or_create_frame("map").unwrap();
    let odom = tree.find_or_create_frame("odom").unwrap();
    let base = tree.find_or_create_frame("base_footprint").unwrap();
    let arm_base = tree.find_or_create_frame("arm_base").unwrap();
    let ee = tree.find_or_create_frame("ee_link").unwrap();
    let opt = tree.find_or_create_frame("wrist_d405_optical").unwrap();
    let temp_a = tree.find_or_create_frame("temp_a").unwrap();
    let temp_b = tree.find_or_create_frame("temp_b").unwrap();

    let p_dyn = Pose3::from_xyz_rpy([0.1, -0.2, 0.3], [0.05, -0.1, 0.2]).unwrap();
    let p_stat = Pose3::from_xyz_rpy([0.05, 0.0, 0.2], [0.0, 0.0, 0.0]).unwrap();
    let opts = QueryOptions {
        mode: QueryMode::Interpolate,
        max_extrapolation_ns: None,
    };

    tree.set(map, odom, 100, p_dyn).unwrap();
    tree.set(odom, base, 100, p_dyn).unwrap();
    tree.set_static(base, arm_base, p_stat).unwrap();
    tree.set(arm_base, ee, 100, p_dyn).unwrap();
    tree.set_static(ee, opt, Pose3::BODY_TO_OPTICAL).unwrap();

    let late_key = FrameKey::from_name("late_sensor");
    let mut name_buf = [0u8; MAX_FRAME_NAME_LEN];
    let mut pts_f64 = [[0.1, 0.2, 0.3]; 8];
    let mut pts_f32 = [[0.1_f32, 0.2, 0.3]; 8];
    let mut frame_visit_count = 0usize;
    let mut ok = true;

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING_ENABLED.store(true, Ordering::SeqCst);

    // New frame creation and naming after PoseTree::new() must also allocate 0 bytes
    ok &= tree.find_or_create_frame("extra_sensor").is_ok();
    ok &= tree.find_or_create_frame_by_key(late_key).is_ok();
    ok &= tree.register_frame_name(late_key, "late_sensor").is_ok();
    ok &= tree.frame_key(opt).is_some();
    ok &= tree.frame_name(opt, &mut name_buf).is_some();
    tree.for_each_frame(|_, _, _| frame_visit_count += 1);

    for i in 1..=10_000_i64 {
        let stamp = 100 + i * 1_000_000;
        // Lookup existing frame
        ok &= tree.find_or_create_frame("wrist_d405_optical").is_ok();

        // Dynamic writes (monotonic + reversed + wrap-around after 1024)
        let v1 = tree.set(map, odom, stamp, p_dyn);
        let v2 = tree.set(base, odom, stamp, p_dyn);
        let v3 = tree.set(arm_base, ee, stamp, p_dyn);
        ok &= v1.is_ok() && v2.is_ok() && v3.is_ok();

        // Static hot-reload
        if i % 100 == 0 {
            ok &= tree.set_static(base, arm_base, p_stat).is_ok();
        }

        // Edge remove + re-create exercising tombstone LRU reclamation
        if i % 50 == 0 {
            ok &= tree.set(temp_a, temp_b, stamp, p_dyn).is_ok();
            ok &= tree.remove_edge(temp_a, temp_b).is_ok();
        }

        // Multi-hop get, snapshot get_at_version, get_latest, and point transforms
        let q = tree.get(map, opt, stamp, opts);
        ok &= q.is_ok();
        if let Ok(ver) = v3 {
            ok &= tree.get_at_version(opt, map, stamp, ver, opts).is_ok();
        }
        ok &= tree.get_latest(map, opt).is_ok();
        ok &= tree
            .transform_points_f64(map, opt, stamp, opts, &mut pts_f64)
            .is_ok();
        ok &= tree
            .transform_points_f32(map, opt, stamp, opts, &mut pts_f32)
            .is_ok();
    }

    COUNTING_ENABLED.store(false, Ordering::SeqCst);

    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let reallocs = REALLOC_COUNT.load(Ordering::SeqCst);
    println!(
        "zero_alloc: allocs={allocs}, reallocs={reallocs}, visited_frames={frame_visit_count}"
    );

    assert!(ok, "hot-path operations encountered an unexpected error");
    assert_eq!(frame_visit_count, 10);
    assert_eq!(allocs, 0, "expected 0 heap allocations, saw {allocs}");
    assert_eq!(reallocs, 0, "expected 0 heap reallocations, saw {reallocs}");
}
