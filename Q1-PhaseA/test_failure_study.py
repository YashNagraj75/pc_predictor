# Checks of failure_study.py on a small predictor (CPU).   python test_failure_study.py <tmp dir>
import sys, runpy
tmp = sys.argv[1]
sys.argv = ["failure_study.py", "run", tmp, "--arms", "bp,std,err,both,hi,prec,ours", "--steps", "2", "--batch", "32", "--n", "16", "--depth", "2", "--cg", "200"]
N = runpy.run_path("failure_study.py"); import numpy as np, jax, jax.numpy as jnp, equinox as eqx
p, B, AR, lv = N["pred0"], (N["cf"], N["mf"], N["Yf"]), N["AR"], N["lv"]
lam, h = N["gain_dir"](p, B); nh = float(np.sqrt(sum(float(jnp.sum(x ** 2)) for x in lv(h)))); f = lambda q: float(np.mean(np.log(np.asarray(N["gain_dir"](q, B)[0]))))
for d in (1e-2, 3e-2):                           # predicted against real change of the mean log gain along its own gradient
    add = lambda sg: eqx.apply_updates(p, jax.tree_util.tree_map(lambda x: sg * d / nh * x, h)); num = (f(add(1)) - f(add(-1))) / (2 * d); print("gain direction: predicted %.4f, finite difference %.4f" % (nh, num)); assert abs(num / nh - 1) < 0.05
gb = N["g_fix"](p, B, AR["bp"])[0]; e, r = N["g_end"](p, B, dict(rho=1e5)); c = N["stat"](e, gb); print("end point at rho 1e5 against BP: cos %.5f, residual %.1e" % (c[0], float(np.max(r)))); assert c[0] > 0.999
for rho in (30.0, 3.0):                          # long relaxation must approach the end point (small predictor: nearly linear)
    e, r = N["g_end"](p, B, dict(rho=rho)); t = N["g_fix"](p, B, dict(m="epc", rho=rho), 400)[0]; print("rho %g: 400 steps against the end point: cos %.4f, 20 steps %.4f, end against BP %.4f, residual %.1e" % (rho, N["stat"](t, e)[0], N["stat"](N["g_fix"](p, B, dict(m="epc", rho=rho), 20)[0], e)[0], N["stat"](e, gb)[0], float(np.max(r)))); assert N["stat"](t, e)[0] > 0.98
print("TESTS PASS")
