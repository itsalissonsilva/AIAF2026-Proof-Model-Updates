import Lake
open Lake DSL

package pcmu

lean_lib PCMU where
  roots := #[`PCMU.Basic, `PCMU.Rule, `PCMU.Composition]

@[default_target]
lean_exe pcmu_check where
  root := `Main

@[default_target]
lean_exe pcmu_rule where
  root := `RuleMain

lean_exe pcmu_suffix where
  root := `Suffix
