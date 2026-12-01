use std::fmt::Display;

use egg::{FromOp, Id, Language, RecExpr};
use serde::{Deserialize, Deserializer, Serialize};

/// An extracted expression paired with the canonical parent e-class [`Id`] of
/// each node in post-order.
///
/// Invariant: `origins.len() == expr.len()`, and `expr` is an uncompacted
/// post-order tree so its node indices survive `Display` / `FromStr`
/// round-tripping 1-to-1.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(bound(serialize = "L: Language + Display"))]
pub struct Guide<L> {
    expr: RecExpr<L>,
    origins: Vec<Id>,
}

impl<L: Language> Guide<L> {
    /// Pair a post-order `expr` with its per-node parent e-class origins.
    ///
    /// # Panics
    ///
    /// Panics if `origins.len() != expr.len()`.
    #[must_use]
    pub fn new(expr: RecExpr<L>, origins: Vec<Id>) -> Self {
        assert_eq!(
            expr.len(),
            origins.len(),
            "guide origins length ({}) must match expr node count ({})",
            origins.len(),
            expr.len(),
        );
        Self { expr, origins }
    }

    #[must_use]
    pub const fn expr(&self) -> &RecExpr<L> {
        &self.expr
    }

    #[must_use]
    pub fn into_expr(self) -> RecExpr<L> {
        self.expr
    }

    #[must_use]
    pub fn origins(&self) -> &[Id] {
        &self.origins
    }
}

/// Incremental post-order builder for [`Guide`].
#[derive(Debug)]
pub struct GuideBuilder<L> {
    expr: RecExpr<L>,
    origins: Vec<Id>,
}

impl<L: Language> GuideBuilder<L> {
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            expr: RecExpr::default(),
            origins: Vec::with_capacity(capacity),
        }
    }

    pub fn push(&mut self, node: L, origin: Id) -> Id {
        let id = self.expr.add(node);
        self.origins.push(origin);
        id
    }

    #[must_use]
    pub fn finish(self) -> Guide<L> {
        Guide::new(self.expr, self.origins)
    }
}

impl<'de, L> Deserialize<'de> for Guide<L>
where
    L: Language + FromOp,
    L::Error: Display,
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct RawGuide {
            expr: String,
            origins: Vec<Id>,
        }

        let raw = RawGuide::deserialize(deserializer)?;
        let expr: RecExpr<L> = raw.expr.parse().map_err(serde::de::Error::custom)?;
        if expr.len() != raw.origins.len() {
            return Err(serde::de::Error::custom(format!(
                "guide origins length ({}) does not match expr node count ({})",
                raw.origins.len(),
                expr.len(),
            )));
        }
        Ok(Self {
            expr,
            origins: raw.origins,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::langs::math::{self, Math, TinyConstVal};
    use crate::langs::prop::Prop;
    use num_bigint::BigInt;
    use num_rational::Ratio;

    #[test]
    fn math_guide_json_roundtrips_with_origins() {
        let mut expr = RecExpr::default();
        let x = expr.add(math::sym("x"));
        let c = expr.add(Math::Constant(Ratio::new(
            BigInt::from(-1),
            BigInt::from(2),
        )));
        let mul = expr.add(Math::Mul([x, c]));
        let tc = expr.add(Math::TinyConst(TinyConstVal(Ratio::new(
            BigInt::from(3),
            BigInt::from(4),
        ))));
        let _root = expr.add(Math::Add([mul, tc]));
        let origins = [5, 11, 147, 42, 263].into_iter().map(Id::from).collect();
        let guide = Guide::new(expr, origins);

        let json = serde_json::to_string(&guide).unwrap();
        assert_eq!(
            json,
            r#"{"expr":"(+ (* x -1/2) tinyconst_3/4)","origins":[5,11,147,42,263]}"#
        );

        let parsed: Guide<Math> = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, guide);
    }

    #[test]
    fn prop_guide_json_roundtrips_with_origins() {
        let mut expr = RecExpr::default();
        let a = expr.add(Prop::Symbol("a".into()));
        let not_a = expr.add(Prop::Not(a));
        let t = expr.add(Prop::Bool(true));
        let _root = expr.add(Prop::Implies([not_a, t]));
        let origins = [7, 13, 9, 21].into_iter().map(Id::from).collect();
        let guide = Guide::new(expr, origins);

        let json = serde_json::to_string(&guide).unwrap();
        assert_eq!(json, r#"{"expr":"(-> (~ a) true)","origins":[7,13,9,21]}"#);

        let parsed: Guide<Prop> = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, guide);
    }

    #[test]
    fn deserialize_rejects_mismatched_origins_length() {
        let bad = r#"{"expr":"(+ x 1)","origins":[0,1]}"#;
        let err = serde_json::from_str::<Guide<Math>>(bad).unwrap_err();
        assert!(err.to_string().contains("origins length"));
    }
}
