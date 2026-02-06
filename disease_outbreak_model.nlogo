;; Disease Outbreak Simulation Model (SEIR with Extensions)
;; This model simulates disease spread with realistic parameters for ML training

globals [
  ;; Disease tracking
  num-susceptible
  num-exposed
  num-infected
  num-recovered
  num-deceased
  
  ;; Epidemic metrics
  R0-current
  peak-infections
  outbreak-day
  
  ;; Environmental factors
  season-factor
  mobility-factor
  
  ;; Data collection
  daily-data
  intervention-active?
]

turtles-own [
  disease-state     ;; "S", "E", "I", "R", "D"
  infection-day
  exposure-day
  days-infected
  days-exposed
  immunity-level
  age-group        ;; 0: child, 1: adult, 2: elderly
  vaccination-status
]

to setup
  clear-all
  reset-ticks
  
  set intervention-active? false
  set daily-data []
  set peak-infections 0
  set outbreak-day 0
  
  ;; Create population
  create-turtles population-size [
    setxy random-xcor random-ycor
    set shape "person"
    set disease-state "S"
    set size 1
    set color blue
    
    ;; Assign age group
    let r random 100
    ifelse r < 20 [
      set age-group 0  ;; 20% children
    ][
      ifelse r < 75 [
        set age-group 1  ;; 55% adults
      ][
        set age-group 2  ;; 25% elderly
      ]
    ]
    
    ;; Vaccination
    set vaccination-status false
    if random 100 < initial-vaccination-rate [
      set vaccination-status true
      set immunity-level 0.7 + random-float 0.2
    ]
    
    set immunity-level 0
  ]
  
  ;; Initialize outbreak with patient zero(s)
  ask n-of initial-infected turtles [
    set disease-state "I"
    set color red
    set infection-day 0
    set days-infected 0
  ]
  
  update-counts
end

to go
  if ticks >= simulation-days [ 
    export-data
    stop 
  ]
  
  ;; Update environmental factors
  update-environment
  
  ;; Check for interventions
  check-interventions
  
  ;; Agent behaviors
  ask turtles [
    move
    
    ;; Disease progression
    if disease-state = "E" [ progress-exposed ]
    if disease-state = "I" [ progress-infected ]
    
    ;; Transmission
    if disease-state = "I" [ transmit-disease ]
  ]
  
  update-counts
  collect-daily-data
  
  ;; Track peak
  if num-infected > peak-infections [
    set peak-infections num-infected
    set outbreak-day ticks
  ]
  
  tick
end

to move
  ;; Movement based on disease state and mobility
  let movement-distance base-movement-distance * mobility-factor
  
  if disease-state = "I" [
    ;; Infected individuals move less (symptomatic)
    set movement-distance movement-distance * 0.3
  ]
  
  if disease-state = "E" [
    ;; Exposed move normally (asymptomatic)
    set movement-distance movement-distance * 1.0
  ]
  
  rt random 360
  fd random-float movement-distance
end

to transmit-disease
  ;; Only infected individuals can transmit
  let nearby-susceptible turtles in-radius infection-radius with [disease-state = "S"]
  
  ask nearby-susceptible [
    ;; Calculate transmission probability
    let base-prob transmission-probability * season-factor
    
    ;; Reduce by immunity/vaccination
    if vaccination-status [
      set base-prob base-prob * (1 - immunity-level)
    ]
    
    ;; Intervention effects
    if intervention-active? [
      set base-prob base-prob * (1 - intervention-effectiveness / 100)
    ]
    
    ;; Attempt transmission
    if random-float 1.0 < base-prob [
      set disease-state "E"
      set color yellow
      set exposure-day ticks
      set days-exposed 0
    ]
  ]
end

to progress-exposed
  set days-exposed days-exposed + 1
  
  ;; Move from Exposed to Infected after incubation period
  if days-exposed >= incubation-period [
    set disease-state "I"
    set color red
    set infection-day ticks
    set days-infected 0
  ]
end

to progress-infected
  set days-infected days-infected + 1
  
  ;; Recovery or death after infectious period
  if days-infected >= infectious-period [
    ;; Calculate mortality based on age
    let mortality-chance base-mortality-rate
    if age-group = 0 [ set mortality-chance mortality-chance * 0.1 ]  ;; Children lower risk
    if age-group = 2 [ set mortality-chance mortality-chance * 5.0 ]  ;; Elderly higher risk
    
    ifelse random-float 1.0 < mortality-chance [
      ;; Death
      set disease-state "D"
      set color black
      set size 0.7
    ][
      ;; Recovery
      set disease-state "R"
      set color green
      set immunity-level 0.9 + random-float 0.1
    ]
  ]
end

to update-environment
  ;; Seasonal effects (sinusoidal pattern)
  let day-of-year (ticks mod 365)
  set season-factor 0.7 + 0.3 * sin (day-of-year * 360 / 365)
  
  ;; Mobility variations (weekend effects, etc.)
  let day-of-week (ticks mod 7)
  ifelse day-of-week < 5 [
    set mobility-factor 1.0  ;; Weekday
  ][
    set mobility-factor 0.6  ;; Weekend - less contact
  ]
end

to check-interventions
  ;; Trigger interventions based on case count
  if num-infected > (population-size * intervention-threshold / 100) and not intervention-active? [
    set intervention-active? true
  ]
  
  ;; Lift interventions when cases drop
  if num-infected < (population-size * 0.01) and intervention-active? [
    set intervention-active? false
  ]
end

to update-counts
  set num-susceptible count turtles with [disease-state = "S"]
  set num-exposed count turtles with [disease-state = "E"]
  set num-infected count turtles with [disease-state = "I"]
  set num-recovered count turtles with [disease-state = "R"]
  set num-deceased count turtles with [disease-state = "D"]
  
  ;; Calculate effective R0
  if num-infected > 0 [
    set R0-current (num-exposed + num-infected) / max (list 1 num-infected)
  ]
end

to collect-daily-data
  ;; Store daily metrics for export
  let data-point (list 
    ticks                          ;; day
    num-susceptible               ;; susceptible
    num-exposed                   ;; exposed
    num-infected                  ;; infected
    num-recovered                 ;; recovered
    num-deceased                  ;; deceased
    season-factor                 ;; seasonal_factor
    mobility-factor               ;; mobility_factor
    (ifelse-value intervention-active? [1] [0])  ;; intervention_active
    R0-current                    ;; R0
  )
  set daily-data lput data-point daily-data
end

to export-data
  ;; Export simulation data to CSV for Python processing
  let filename (word "outbreak_sim_" outbreak-scenario "_" behaviorspace-run-number ".csv")
  
  if file-exists? filename [ file-delete filename ]
  file-open filename
  
  ;; Header
  file-print "day,susceptible,exposed,infected,recovered,deceased,seasonal_factor,mobility_factor,intervention_active,R0"
  
  ;; Data rows
  foreach daily-data [ data-row ->
    file-print reduce [[a b] -> (word a "," b)] data-row
  ]
  
  file-close
  
  print (word "Data exported to: " filename)
end
@#$#@#$#@
GRAPHICS-WINDOW
210
10
647
448
-1
-1
13.0
1
10
1
1
1
0
1
1
1
-16
16
-16
16
1
1
1
ticks
30.0

BUTTON
15
25
88
58
Setup
setup
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
1

BUTTON
95
25
168
58
Go
go
T
1
T
OBSERVER
NIL
NIL
NIL
NIL
0

SLIDER
15
75
187
108
population-size
population-size
100
2000
1000.0
50
1
NIL
HORIZONTAL

SLIDER
15
115
187
148
initial-infected
initial-infected
1
20
5.0
1
1
NIL
HORIZONTAL

SLIDER
15
155
187
188
transmission-probability
transmission-probability
0
0.5
0.15
0.01
1
NIL
HORIZONTAL

SLIDER
15
195
187
228
incubation-period
incubation-period
1
14
5.0
1
1
days
HORIZONTAL

SLIDER
15
235
187
268
infectious-period
infectious-period
3
21
10.0
1
1
days
HORIZONTAL

SLIDER
15
275
187
308
infection-radius
infection-radius
1
5
2.0
0.1
1
NIL
HORIZONTAL

SLIDER
15
315
187
348
base-mortality-rate
base-mortality-rate
0
0.1
0.02
0.001
1
NIL
HORIZONTAL

MONITOR
665
25
767
70
Susceptible
num-susceptible
0
1
11

MONITOR
665
80
767
125
Exposed
num-exposed
0
1
11

MONITOR
665
135
767
180
Infected
num-infected
0
1
11

MONITOR
665
190
767
235
Recovered
num-recovered
0
1
11

MONITOR
665
245
767
290
Deceased
num-deceased
0
1
11

PLOT
665
305
980
500
Disease Progression
Days
Count
0.0
100.0
0.0
100.0
true
true
"" ""
PENS
"Susceptible" 1.0 0 -13345367 true "" "plot num-susceptible"
"Exposed" 1.0 0 -1184463 true "" "plot num-exposed"
"Infected" 1.0 0 -2674135 true "" "plot num-infected"
"Recovered" 1.0 0 -10899396 true "" "plot num-recovered"
"Deceased" 1.0 0 -16777216 true "" "plot num-deceased"

SLIDER
15
355
187
388
simulation-days
simulation-days
30
730
365.0
1
1
days
HORIZONTAL

SLIDER
15
395
187
428
initial-vaccination-rate
initial-vaccination-rate
0
80
30.0
5
1
%
HORIZONTAL

SLIDER
15
435
187
468
intervention-threshold
intervention-threshold
1
20
5.0
0.5
1
%
HORIZONTAL

SLIDER
15
475
187
508
intervention-effectiveness
intervention-effectiveness
0
90
50.0
5
1
%
HORIZONTAL

CHOOSER
15
515
187
560
outbreak-scenario
outbreak-scenario
"baseline" "high_transmission" "low_transmission" "seasonal" "intervention_early" "intervention_late"
0

MONITOR
780
25
880
70
R0 (current)
R0-current
2
1
11

MONITOR
780
80
880
125
Peak Cases
peak-infections
0
1
11

MONITOR
780
135
880
180
Outbreak Day
outbreak-day
0
1
11

SLIDER
15
570
187
603
base-movement-distance
base-movement-distance
0.1
2
0.5
0.1
1
NIL
HORIZONTAL

MONITOR
780
190
880
235
Intervention?
intervention-active?
0
1
11

TEXTBOX
20
615
185
645
Disease Parameters
14
0.0
1

TEXTBOX
670
10
820
28
Population Status
14
0.0
1

TEXTBOX
785
10
935
28
Epidemic Metrics
14
0.0
1
@#$#@#$#@
## WHAT IS IT?

This model simulates disease outbreak dynamics using an SEIR (Susceptible-Exposed-Infected-Recovered) framework with additional mortality and intervention mechanisms. It generates realistic outbreak data for machine learning applications.

## HOW IT WORKS

Agents move through a spatial environment and can transition between disease states:
- **Susceptible (S)**: Healthy individuals who can contract the disease
- **Exposed (E)**: Infected but not yet infectious (incubation period)
- **Infected (I)**: Actively infectious and can spread disease
- **Recovered (R)**: Immune after recovery
- **Deceased (D)**: Fatal outcomes

The model incorporates:
- Age-stratified mortality rates
- Seasonal transmission variations
- Mobility patterns (weekday/weekend)
- Vaccination coverage
- Dynamic interventions based on case thresholds

## HOW TO USE IT

1. **Setup**: Configure parameters and click "Setup"
2. **Go**: Run the simulation
3. **Parameters**:
   - Population size and initial cases
   - Disease characteristics (transmission, incubation, infectious periods)
   - Intervention settings
   - Scenario selection for different outbreak patterns

## SCENARIOS

- **baseline**: Standard outbreak with moderate parameters
- **high_transmission**: Highly contagious disease
- **low_transmission**: Slowly spreading disease
- **seasonal**: Strong seasonal effects
- **intervention_early**: Early intervention activation
- **intervention_late**: Delayed intervention response

## DATA EXPORT

The model automatically exports daily outbreak data to CSV files when the simulation completes, suitable for training deep learning models.

## CREDITS

Disease Outbreak Prediction Project
For Data Science Final Project
@#$#@#$#@
default
true
0
Polygon -7500403 true true 150 5 40 250 150 205 260 250

person
false
0
Circle -7500403 true true 110 5 80
Polygon -7500403 true true 105 90 120 195 90 285 105 300 135 300 150 225 165 300 195 300 210 285 180 195 195 90
Rectangle -7500403 true true 127 79 172 94
Polygon -7500403 true true 195 90 240 150 225 180 165 105
Polygon -7500403 true true 105 90 60 150 75 180 135 105
@#$#@#$#@
NetLogo 6.4.0
@#$#@#$#@
@#$#@#$#@
@#$#@#$#@
<experiments>
  <experiment name="outbreak_scenarios" repetitions="10" runMetricsEveryStep="false">
    <setup>setup</setup>
    <go>go</go>
    <metric>peak-infections</metric>
    <metric>outbreak-day</metric>
    <metric>num-deceased</metric>
    <enumeratedValueSet variable="population-size">
      <value value="1000"/>
    </enumeratedValueSet>
    <enumeratedValueSet variable="initial-infected">
      <value value="5"/>
    </enumeratedValueSet>
    <enumeratedValueSet variable="simulation-days">
      <value value="365"/>
    </enumeratedValueSet>
    <enumeratedValueSet variable="outbreak-scenario">
      <value value="&quot;baseline&quot;"/>
      <value value="&quot;high_transmission&quot;"/>
      <value value="&quot;low_transmission&quot;"/>
      <value value="&quot;seasonal&quot;"/>
      <value value="&quot;intervention_early&quot;"/>
      <value value="&quot;intervention_late&quot;"/>
    </enumeratedValueSet>
    <steppedValueSet variable="transmission-probability" first="0.05" step="0.05" last="0.25"/>
    <steppedValueSet variable="initial-vaccination-rate" first="0" step="20" last="60"/>
  </experiment>
</experiments>
@#$#@#$#@
@#$#@#$#@
default
0.0
-0.2 0 0.0 1.0
0.0 1 1.0 0.0
0.2 0 0.0 1.0
link direction
true
0
Line -7500403 true 150 150 90 180
Line -7500403 true 150 150 210 180
@#$#@#$#@
0
@#$#@#$#@
