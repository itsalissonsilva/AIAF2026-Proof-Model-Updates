import Lake
open Lake DSL

package pcmu

lean_lib PCMU

@[default_target]
lean_exe pcmu_check where
  root := `Main
