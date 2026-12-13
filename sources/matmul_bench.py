
import jax, jax.numpy as jnp, time
print("backend", jax.default_backend())
for prec in ["highest","high"]:
    try:
        with jax.default_matmul_precision(prec):
            f=jax.jit(lambda a,b: a@b)
            a=jax.random.normal(jax.random.PRNGKey(0),(8192,8192),dtype=jnp.float32)
            b=jax.random.normal(jax.random.PRNGKey(1),(8192,8192),dtype=jnp.float32)
            _=f(a,b).block_until_ready()
            t0=time.time()
            for _ in range(10): _=f(a,b).block_until_ready()
            dt=(time.time()-t0)/10
            flops=2*8192**3/dt/1e12
            print(f"{prec}: {dt:.3f}s/matmul = {flops:.1f} TFLOPS")
    except Exception as e:
        print(prec,"ERR",e)
