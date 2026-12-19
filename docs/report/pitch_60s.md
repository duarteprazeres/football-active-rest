# Pitch (60 seconds)

When a player stops, was that the right decision, or was there a move worth more? We measure it.

We take 20 A-League matches and every moment a player moves at 6 km/h or less for three seconds. A "ghost" version of the player then replans every 0.3 seconds, seeing only what had already happened, and looks for the best place to rest or the best run. We compare it with what the player really did, counting offside, and reporting the energy a run would cost. If something clearly better existed, the rest is "reposition"; if not, the rest is valued.

The answer depends on role and moment. In attacking organisation, centre-backs were already well positioned in 98% of their rests, wingers in 55%. Overall, about one rest in five had a better place.

We also report what failed: our first model was refuted by its own test, and the defensive reading is indicative, not a recommendation.

It is an open Python package: one match is enough, and the output is clips a coach can read.

## Supporting points

- **Rigour.** Decision rules were registered before running, and the post-hoc steps are declared; negative results and one rule missed by 1.7 cm are declared.
- **Practical.** Three views for coaches and analysts: position by game moment, individual player profile (with shrinkage for small samples) and team style.
- **Honest scope.** Spatial and indicative on defence; 3D body pose was run on two matches and is not informative (the 6 km/h threshold stays); the blind coach evaluation is not done.
