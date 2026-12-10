import Lake
open Lake DSL

package pcmu

lean_lib PCMU where
  roots := #[`PCMU.Basic, `PCMU.Rule]

@[default_target]
lean_exe pcmu_check where
  root := `Main

@[default_target]
lean_exe pcmu_rule where
  root := `RuleMain
