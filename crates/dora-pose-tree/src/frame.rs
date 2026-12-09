/// Maximum UTF-8 byte length for a registered frame name.
pub const MAX_FRAME_NAME_LEN: usize = 64;

/// Dense internal identifier for a registered frame within a `PoseTree`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct FrameId(pub u32);

/// Deterministic 64-bit FNV-1a hash of a canonical UTF-8 frame name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct FrameKey(pub u64);

const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

impl FrameKey {
    /// Compute the canonical 64-bit FNV-1a hash of `name`.
    pub const fn from_name(name: &str) -> Self {
        let bytes = name.as_bytes();
        let mut hash = FNV1A_64_OFFSET_BASIS;
        let mut i = 0;
        while i < bytes.len() {
            hash ^= bytes[i] as u64;
            hash = hash.wrapping_mul(FNV1A_64_PRIME);
            i += 1;
        }
        Self(hash)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_fnv1a_64(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    #[test]
    fn test_frame_key_fnv1a_deterministic() {
        let name = "wrist_d405_optical";
        let expected = FrameKey(reference_fnv1a_64(name.as_bytes()));
        assert_eq!(FrameKey::from_name(name), expected);
        assert_eq!(FrameKey::from_name(name), FrameKey::from_name(name));
        assert_ne!(
            FrameKey::from_name(name),
            FrameKey::from_name("front_d415_optical")
        );
    }
}
