# STEP#1: define the output directory area.
#
if {[llength $argv] >= 1} {
    set verilogFile [lindex $argv 0]
}
if {[llength $argv] >= 2} {
    set outputDir [lindex $argv 1]
}
if {[llength $argv] >= 3} {
    set topName [lindex $argv 2]
}
if {![info exists outputDir]} {
    set outputDir rpt
}
if {![info exists verilogFile]} {
    set verilogFile MiCoSoc.v
}
if {![info exists topName]} {
    set topName MiCoSoc
}
file mkdir $outputDir

set clk_period 4
set clock_name socCtrl_systemClk
#
# STEP#2: setup design sources and constraints
#
read_verilog [ glob $verilogFile ]
#
# STEP#3: run synthesis, write design checkpoint, report timing, 
# and utilization estimates
#
synth_design -top $topName -part xcau25p-sfvb784-1-i

# STEP#4: run logic optimization, placement and physical logic optimization, 
# write design checkpoint, report utilization and timing estimates
#

create_clock -period $clk_period [get_ports $clock_name] 

opt_design
place_design
phys_opt_design
report_utilization -file $outputDir/util.rpt
report_utilization -hierarchical -file $outputDir/hier_util.rpt
#
# STEP#5: run the router, write the post-route design checkpoint, report the routing
# status, report timing, power, and DRC, and finally save the Verilog netlist.
#
route_design

# Refine the Timing Constraints
report_timing

set slack [get_property SLACK [get_timing_paths]]
set min_period [expr $clk_period - $slack]
create_clock -period $min_period [get_ports $clock_name]

report_timing_summary -file $outputDir/timing_summary.rpt
report_power -file $outputDir/power.rpt
report_drc -file $outputDir/drc.rpt
