"""One common spacetime for all stations; avoid subtraction of large Unix times."""
def predicted_arrivals(forward, slowness, event, hypothesis):
    times,tape=forward.times(slowness,hypothesis.xyz,event.receivers)
    return hypothesis.t0+times,tape
