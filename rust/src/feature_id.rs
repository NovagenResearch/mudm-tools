/// The tiler's own feature id, shared by the 2D and the 3D tiler: a row number
/// that a generator hands out, counting up from 0. It is held, written to the
/// temp fragment files and written to Parquet at this width.
pub type FeatureId = u64;

/// The largest value of a generator's id counter: 2^53 − 1, the largest
/// integer that is exact in JSON and in a JavaScript number. The counter never
/// passes it, so a generator holds at most this many features, with ids
/// 0 .. MAX_FEATURE_ID − 1.
pub const MAX_FEATURE_ID: FeatureId = (1 << 53) - 1;

/// The id counter after assigning `add` more ids from `current`, or an error
/// when that would pass `MAX_FEATURE_ID`. Every ingest path advances its
/// counter through this before it writes the fragments of the ids it assigns.
pub fn checked_next_fid(current: FeatureId, add: usize) -> Result<FeatureId, String> {
    FeatureId::try_from(add)
        .ok()
        .and_then(|add| current.checked_add(add))
        .filter(|&next| next <= MAX_FEATURE_ID)
        .ok_or_else(|| {
            format!("feature ids exhausted: {} + {} exceeds {}", current, add, MAX_FEATURE_ID)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_limit_is_the_largest_integer_exact_in_a_javascript_number() {
        assert_eq!(MAX_FEATURE_ID, 9_007_199_254_740_991);
        // exact as an f64; past 2^53 integers are not (2^53 + 1 reads back as 2^53)
        assert_eq!(MAX_FEATURE_ID as f64 as FeatureId, MAX_FEATURE_ID);
        assert_eq!((MAX_FEATURE_ID + 2) as f64 as FeatureId, MAX_FEATURE_ID + 1);
    }

    #[test]
    fn checked_next_fid_errors_at_the_limit() {
        assert_eq!(checked_next_fid(0, 0), Ok(0));
        assert_eq!(checked_next_fid(7, 3), Ok(10));
        // no break at 2^32
        assert_eq!(checked_next_fid(4_294_967_295, 1), Ok(4_294_967_296));
        assert_eq!(checked_next_fid(4_294_967_290, 100), Ok(4_294_967_390));
        // up to the limit, and not one past it
        assert_eq!(checked_next_fid(MAX_FEATURE_ID - 1, 1), Ok(MAX_FEATURE_ID));
        assert_eq!(checked_next_fid(MAX_FEATURE_ID, 0), Ok(MAX_FEATURE_ID));
        assert_eq!(
            checked_next_fid(MAX_FEATURE_ID - 1, 2),
            Err("feature ids exhausted: 9007199254740990 + 2 exceeds 9007199254740991".to_string())
        );
        assert!(checked_next_fid(MAX_FEATURE_ID, 1).is_err());
        assert!(checked_next_fid(1, usize::MAX).is_err());
        // an addition that would wrap a u64 is an error too, not a small id
        assert!(checked_next_fid(FeatureId::MAX, 1).is_err());
    }
}
