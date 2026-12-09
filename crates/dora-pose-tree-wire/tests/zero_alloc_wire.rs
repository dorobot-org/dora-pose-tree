use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use dora_pose_tree::{Pose3, PoseTree, PoseTreeConfig, QueryMode, QueryOptions};
use dora_pose_tree_wire::{
    apply_wire_bytes, decode_packet, encode_dynamic_batch, encode_manifest, encode_remove_batch,
    encode_static_batch, DecodedPacket, PacketKind, TfFrameEntry, TfRemoveEdge, TfWireSample,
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

#[repr(C, align(8))]
struct AlignedBuf<const N: usize>([u8; N]);

#[test]
fn test_zero_alloc_encode_and_apply() {
    let tree_aligned = PoseTree::new(PoseTreeConfig::default());
    let tree_unaligned = PoseTree::new(PoseTreeConfig::default());

    let manifest_entries = [
        TfFrameEntry::from_name("map").unwrap(),
        TfFrameEntry::from_name("odom").unwrap(),
        TfFrameEntry::from_name("base_footprint").unwrap(),
        TfFrameEntry::from_name("arm_base").unwrap(),
        TfFrameEntry::from_name("ee_link").unwrap(),
        TfFrameEntry::from_name("wrist_d405_optical").unwrap(),
        TfFrameEntry::from_name("temp_a").unwrap(),
        TfFrameEntry::from_name("temp_b").unwrap(),
    ];

    let p_dyn = Pose3::from_xyz_rpy([0.1, -0.2, 0.3], [0.05, -0.1, 0.2]).unwrap();
    let p_stat = Pose3::from_xyz_rpy([0.15, 0.0, 0.25], [0.0, 0.0, 0.0]).unwrap();
    let static_entries = [
        TfWireSample::static_from_names("base_footprint", "arm_base", p_stat),
        TfWireSample::static_from_names("ee_link", "wrist_d405_optical", Pose3::BODY_TO_OPTICAL),
    ];
    let remove_entries = [TfRemoveEdge::from_names("temp_a", "temp_b")];

    let mut aligned_wire = AlignedBuf([0u8; 1024]);
    let mut unaligned_wire = AlignedBuf([0u8; 1024]);
    let mut static_wire = AlignedBuf([0u8; 512]);
    let mut manifest_wire = AlignedBuf([0u8; 1024]);
    let mut remove_wire = AlignedBuf([0u8; 128]);
    let mut temp_dyn_wire = AlignedBuf([0u8; 256]);

    // Pre-seed static edges and manifest once outside the loop (and re-apply inside loop too)
    let man_n = encode_manifest(&manifest_entries, &mut manifest_wire.0).unwrap();
    let stat_n = encode_static_batch(&static_entries, &mut static_wire.0).unwrap();
    let mut ok = true;
    ok &= apply_wire_bytes(&tree_aligned, &manifest_wire.0[..man_n]).is_ok();
    ok &= apply_wire_bytes(&tree_unaligned, &manifest_wire.0[..man_n]).is_ok();
    ok &= apply_wire_bytes(&tree_aligned, &static_wire.0[..stat_n]).is_ok();
    ok &= apply_wire_bytes(&tree_unaligned, &static_wire.0[..stat_n]).is_ok();

    let map_a = tree_aligned.find_frame("map").unwrap();
    let opt_a = tree_aligned.find_frame("wrist_d405_optical").unwrap();
    let map_u = tree_unaligned.find_frame("map").unwrap();
    let opt_u = tree_unaligned.find_frame("wrist_d405_optical").unwrap();
    let opts = QueryOptions {
        mode: QueryMode::Interpolate,
        max_extrapolation_ns: None,
    };

    let temp_dyn_wire_init = [TfWireSample::from_names("late_a", "late_b", 1, p_dyn)];
    let late_manifest_entries = [
        TfFrameEntry::from_name("late_a").unwrap(),
        TfFrameEntry::from_name("late_b").unwrap(),
    ];
    let mut late_dyn_buf = AlignedBuf([0u8; 256]);
    let mut late_man_buf = AlignedBuf([0u8; 256]);
    let late_dyn_n = encode_dynamic_batch(&temp_dyn_wire_init, &mut late_dyn_buf.0[1..]).unwrap();
    let late_man_n = encode_manifest(&late_manifest_entries, &mut late_man_buf.0[1..]).unwrap();

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING_ENABLED.store(true, Ordering::SeqCst);

    // Placeholder creation + late manifest naming after init must also perform 0 heap allocations
    ok &= apply_wire_bytes(&tree_unaligned, &late_dyn_buf.0[1..1 + late_dyn_n]).is_ok();
    ok &= apply_wire_bytes(&tree_unaligned, &late_man_buf.0[1..1 + late_man_n]).is_ok();
    ok &= tree_unaligned.find_frame("late_a").is_some();
    ok &= tree_unaligned.find_frame("late_b").is_some();

    for i in 1..=10_000_i64 {
        let stamp = i * 1_000_000;
        let samples = [
            TfWireSample::from_names("map", "odom", stamp, p_dyn),
            TfWireSample::from_names("odom", "base_footprint", stamp, p_dyn),
            TfWireSample::from_names("arm_base", "ee_link", stamp, p_dyn),
        ];

        // Aligned encode + decode + apply
        let n_aligned = match encode_dynamic_batch(&samples, &mut aligned_wire.0) {
            Ok(n) => n,
            Err(_) => {
                ok = false;
                break;
            }
        };
        if let Ok(DecodedPacket::DynamicBatch(records)) =
            decode_packet(&aligned_wire.0[..n_aligned])
        {
            ok &= records.is_aligned();
            ok &= records.iter().count() == 3;
        } else {
            ok = false;
        }
        match apply_wire_bytes(&tree_aligned, &aligned_wire.0[..n_aligned]) {
            Ok(report) => ok &= report.kind == PacketKind::DynamicBatch && report.applied == 3,
            Err(_) => ok = false,
        }

        // Unaligned (+1 offset) encode + decode + apply
        let n_unaligned = match encode_dynamic_batch(&samples, &mut unaligned_wire.0[1..]) {
            Ok(n) => n,
            Err(_) => {
                ok = false;
                break;
            }
        };
        if let Ok(DecodedPacket::DynamicBatch(records)) =
            decode_packet(&unaligned_wire.0[1..1 + n_unaligned])
        {
            ok &= !records.is_aligned();
            ok &= records.iter().count() == 3;
        } else {
            ok = false;
        }
        match apply_wire_bytes(&tree_unaligned, &unaligned_wire.0[1..1 + n_unaligned]) {
            Ok(report) => ok &= report.kind == PacketKind::DynamicBatch && report.applied == 3,
            Err(_) => ok = false,
        }

        if i % 100 == 0 {
            if let Ok(sn) = encode_static_batch(&static_entries, &mut static_wire.0[1..]) {
                ok &= apply_wire_bytes(&tree_unaligned, &static_wire.0[1..1 + sn]).is_ok();
            } else {
                ok = false;
            }
            if let Ok(mn) = encode_manifest(&manifest_entries, &mut manifest_wire.0[1..]) {
                ok &= apply_wire_bytes(&tree_unaligned, &manifest_wire.0[1..1 + mn]).is_ok();
            } else {
                ok = false;
            }
        }

        if i % 200 == 0 {
            let temp_sample = [TfWireSample::from_names("temp_a", "temp_b", stamp, p_dyn)];
            if let Ok(tn) = encode_dynamic_batch(&temp_sample, &mut temp_dyn_wire.0[1..]) {
                ok &= apply_wire_bytes(&tree_unaligned, &temp_dyn_wire.0[1..1 + tn]).is_ok();
            } else {
                ok = false;
            }
            if let Ok(rn) = encode_remove_batch(&remove_entries, &mut remove_wire.0[1..]) {
                ok &= apply_wire_bytes(&tree_unaligned, &remove_wire.0[1..1 + rn]).is_ok();
            } else {
                ok = false;
            }
        }

        ok &= tree_aligned.get(map_a, opt_a, stamp, opts).is_ok();
        ok &= tree_unaligned.get(map_u, opt_u, stamp, opts).is_ok();
    }

    COUNTING_ENABLED.store(false, Ordering::SeqCst);

    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let reallocs = REALLOC_COUNT.load(Ordering::SeqCst);
    println!("zero_alloc_wire: iterations=10000, allocs={allocs}, reallocs={reallocs}");

    assert!(
        ok,
        "wire encode/apply operations returned an unexpected error"
    );
    assert_eq!(allocs, 0, "expected 0 heap allocations, saw {allocs}");
    assert_eq!(reallocs, 0, "expected 0 heap reallocations, saw {reallocs}");
}
