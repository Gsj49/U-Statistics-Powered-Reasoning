"""Explicit probe events; terminal selections are never computed."""
def validate_schedule(steps, total_steps):
    values=list(steps)
    if any(isinstance(x,bool) or not isinstance(x,int) for x in values):
        raise ValueError('Probe steps must be integers')
    if values!=sorted(set(values)) or not values or values[0]!=0:
        raise ValueError('Probe steps must be unique, increasing, and include zero')
    if values[-1]>=total_steps or values[0]<0:
        raise ValueError('Probe events must precede the terminal training step')
    return values

def due(step, steps, total_steps):
    return int(step) in validate_schedule(steps,total_steps) and int(step)<total_steps
