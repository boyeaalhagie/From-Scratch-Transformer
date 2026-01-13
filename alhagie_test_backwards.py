import numpy as np

def print_matrix(m, name=None):
    """Print matrix in the same format as the handwritten notes"""
    if name:
        print(f"{name} = ", end="")
    
    if m.ndim == 1:
        print(f"[{' '.join([str(x) for x in m])}]")
    else:
        print("[", end="")
        for i, row in enumerate(m):
            if i > 0:
                print(" ", end="")
            print(f"[{' '.join([str(x) for x in row])}]", end="")
            if i < len(m) - 1:
                print()
        print("]")


def linear_layer_case1():
    """Linear Layer - Case 1: Single input and single output"""
    print("\n1) Linear Layer")
    print("Case 1: Single input and single output")
    
    # Parameters from the notes
    x = np.array([5])
    W = np.array([4])
    b = np.array([2])
    
    print_matrix(x, "x")
    print_matrix(W, "W")
    print_matrix(b, "b")
    
    # Forward pass
    y_hat = W @ x + b
    print_matrix(y_hat, "y_hat = W·x + b")
    
    # Given gradient from upstream
    g = np.array([3])
    print_matrix(g, "g = dJ/dy_hat")
    
    # Gradients
    dJ_dW = g * x
    print_matrix(dJ_dW, "dJ/dW = g·x^T")
    
    dJ_dx = W * g
    print_matrix(dJ_dx, "dJ/dx = W^T·g")
    
    dJ_db = g
    print_matrix(dJ_db, "dJ/db = g")


def linear_layer_case2():
    """Linear Layer - Case 2: Multiple inputs and multiple outputs"""
    print("\nCase 2: Multiple inputs and multiple outputs")
    
    # Parameters from the notes
    x = np.array([5, -2])
    W = np.array([[2, -3], [1, 4]])
    b = np.array([3, -1])
    
    print_matrix(x, "x")
    print_matrix(W, "W")
    print_matrix(b, "b")
    
    # Forward pass
    y_hat = W @ x + b
    print("The output:")
    print_matrix(y_hat, "y_hat = W·x + b")
    
    # Detailed calculation
    intermediate = W @ x
    print(f"= [{W[0,0]} {W[0,1]}][{x[0]}] + [{b[0]}]")
    print(f"  [{W[1,0]} {W[1,1]}][{x[1]}]   [{b[1]}]")
    
    calc1 = W[0,0] * x[0] + W[0,1] * x[1]
    calc2 = W[1,0] * x[0] + W[1,1] * x[1]
    print(f"= [{calc1}] + [{b[0]}] = [{calc1 + b[0]}]")
    print(f"  [{calc2}]   [{b[1]}]   [{calc2 + b[1]}]")
    
    # Given gradient from upstream
    g = np.array([2, 1])
    print_matrix(g, "dJ/dy_hat = g")
    
    # Gradients
    dJ_dW = np.outer(g, x)
    print_matrix(dJ_dW, "dJ/dW = g·x^T")
    
    # Detailed calculation for dJ/dW
    print(f"= [{g[0]}][{x[0]} {x[1]}] = [{g[0]*x[0]} {g[0]*x[1]}]")
    print(f"  [{g[1]}]              [{g[1]*x[0]} {g[1]*x[1]}]")
    
    # Transformation to matrix notation in the notes
    g_reshaped = g.reshape(-1, 1)
    x_reshaped = x.reshape(1, -1)
    dJ_dW_alt = g_reshaped @ x_reshaped
    print_matrix(dJ_dW_alt, "Alternative calculation: ")
    
    dJ_dx = W.T @ g
    print_matrix(dJ_dx, "dJ/dx = W^T·g")
    
    # Detailed calculation for dJ/dx
    Wt = W.T
    print(f"= [{Wt[0,0]} {Wt[0,1]}][{g[0]}]")
    print(f"  [{Wt[1,0]} {Wt[1,1]}][{g[1]}]")
    
    calc1 = Wt[0,0] * g[0] + Wt[0,1] * g[1]
    calc2 = Wt[1,0] * g[0] + Wt[1,1] * g[1]
    print(f"= [{calc1}]")
    print(f"  [{calc2}]")
    
    dJ_db = g
    print_matrix(dJ_db, "dJ/db = g")


def relu_layer_case1():
    """ReLU Layer - Case 1: Single Input ReLU"""
    print("\n2) ReLU Layer")
    print("Case 1: Single Input ReLU")
    
    # Parameters from the notes
    m = np.array([-2, 3])
    print_matrix(m, "m")
    
    # Forward pass
    y_hat = np.maximum(0, m)
    print("output:")
    print_matrix(y_hat, "y_hat = ReLU(m) = max(0,m)")
    
    # Given gradient from upstream
    g = np.array([4, 1])
    print_matrix(g, "dJ/dy_hat = g")
    
    # Gradient
    dJ_dm = g * (m > 0).astype(int)
    print("Gradient:")
    print_matrix(dJ_dm, "dJ/dm = g·I(m>0)")
    
    # Detailed calculation
    indicator = (m > 0).astype(int)
    print(f"dJ/dm = [{g[0]} {g[1]}]·[{indicator[0]} {indicator[1]}] = [{g[0]*indicator[0]} {g[1]*indicator[1]}]")


def relu_layer_case2():
    """ReLU Layer - Case 2: Multi-Element ReLU"""
    print("\nCase 2: Multi-Element ReLU")
    
    # Parameters from the notes
    m = np.array([5, -3, 0])
    print_matrix(m, "m")
    
    # Forward pass
    y_hat = np.maximum(0, m)
    print("output:")
    print_matrix(y_hat, "y_hat = ReLU(m) = max(0,m)")
    
    # Given gradient from upstream
    g = np.array([2, 3, 1])
    print_matrix(g, "dJ/dy_hat = g")
    
    # Gradient
    dJ_dm = g * (m > 0).astype(int)
    print("Gradient:")
    print_matrix(dJ_dm, "dJ/dm = g·I(m>0)")
    
    # Detailed calculation
    indicator = (m > 0).astype(int)
    print(f"dJ/dm = [{g[0]} {g[1]} {g[2]}]·[{indicator[0]} {indicator[1]} {indicator[2]}] = [{g[0]*indicator[0]} {g[1]*indicator[1]} {g[2]*indicator[2]}]")


def mse_loss_layer_case1():
    """MSE Loss Layer - Case 1: Real values for MSE"""
    print("\n3) MSE Loss Layer")
    print("Case 1: Real values for MSE")
    
    # Parameters from the notes
    y_hat = np.array([3, 2])
    y = np.array([1, 1])
    print_matrix(y_hat, "y_hat")
    print_matrix(y, "y")
    
    # Loss calculation
    L = 0.5 * np.sum((y_hat - y) ** 2)
    print(f"L = 1/2 Σ (y_hat - y)^2")
    print(f"L = 1/2 ((3-1)^2 + (2-1)^2)")
    print(f"L = 1/2 (4+1) = 1/2 · 5 = {L}")
    
    # Gradient
    dJ_dy_hat = y_hat - y
    print("Gradient:")
    print_matrix(dJ_dy_hat, "dJ/dy_hat = 2g(y_hat - y); g=1")
    
    # Detailed calculation
    print(f"dJ/dy_hat = 2 · 1 · ([{y_hat[0]} {y_hat[1]}] - [{y[0]} {y[1]}])")
    print(f"dJ/dy_hat = 2 · [{y_hat[0]-y[0]} {y_hat[1]-y[1]}] = [{2*(y_hat[0]-y[0])} {2*(y_hat[1]-y[1])}]")


def mse_loss_layer_case2():
    """MSE Loss Layer - Case 2: Opposite Prediction"""
    print("\nCase 2: Opposite Prediction")
    
    # Parameters from the notes
    y_hat = np.array([-3, 4])
    y = np.array([3, -4])
    print_matrix(y_hat, "y_hat")
    print_matrix(y, "y")
    
    # Loss calculation
    L = 0.5 * np.sum((y_hat - y) ** 2)
    print(f"L = 1/2 Σ (y_hat - y)^2")
    print(f"L = 1/2 ((-3-3)^2 + (4-(-4))^2)")
    print(f"L = 1/2 ((-6)^2 + 8^2)")
    print(f"L = 1/2 (36 + 64)")
    print(f"L = 1/2 · 100 = 50")
    
    # Gradient
    dJ_dy_hat = y_hat - y
    print("Gradient:")
    print_matrix(dJ_dy_hat, "dJ/dy_hat = 2g(y_hat - y); g=1")
    
    # Detailed calculation
    print(f"dJ/dy_hat = 2 · 1 · ([{y_hat[0]} {y_hat[1]}] - [{y[0]} {y[1]}])")
    print(f"dJ/dy_hat = 2 · [{y_hat[0]-y[0]} {y_hat[1]-y[1]}] = [{2*(y_hat[0]-y[0])} {2*(y_hat[1]-y[1])}]")


def frobenius_norm_case1():
    """Frobenius Norm - Case 1"""
    print("\n4) Frobenius Norm")
    print("Case 1:")
    
    # Parameters from the notes
    W = np.array([[2, -1], [3, 2]])
    print_matrix(W, "W")
    lamda = 0.1
    
    # Gradient from upstream
    dJ_ds = 2  # The notes say g = 2
    print(f"dJ/ds = g = {dJ_ds}")
    
    # Calculate the squared Frobenius norm
    s = np.sum(W ** 2)
    print(f"s = ||W||_F^2 = Σ W_ij^2")
    print(f"s = {W[0,0]}^2 + ({W[0,1]})^2 + {W[1,0]}^2 + {W[1,1]}^2")
    print(f"s = 4 + 1 + 9 + 4 = {s}")
    
    # Gradient
    dJ_dW = dJ_ds * W * lamda
    print_matrix(dJ_dW, "dJ/dW = (2g)·lamda·W")
    
    # Detailed calculation
    print(f"dJ/dW = 2({dJ_ds}) · [{W[0,0]} {W[0,1]}]")
    print(f"             [{W[1,0]} {W[1,1]}]")
    
    print(f"dJ/dW = 4 · [{W[0,0]} {W[0,1]}] = [{4*W[0,0]} {4*W[0,1]}]")
    print(f"         [{W[1,0]} {W[1,1]}]   [{4*W[1,0]} {4*W[1,1]}]")


def frobenius_norm_case2():
    """Frobenius Norm - Case 2"""
    print("\nCase 2:")
    
    # Parameters from the notes
    W = np.array([[0, -4], [7, -2]])
    print_matrix(W, "W")
    
    # Gradient from upstream
    dJ_ds = 0.5  # The notes say g = 0.5
    print(f"dJ/ds = g = {dJ_ds}")
    
    # Calculate the squared Frobenius norm
    s = np.sum(W ** 2)
    print(f"s = ||W||_F^2 = Σ W_ij^2")
    print(f"s = {W[0,0]}^2 + ({W[0,1]})^2 + {W[1,0]}^2 + ({W[1,1]})^2")
    print(f"s = 0 + 16 + 49 + 4 = {s}")
    
    # Gradient
    dJ_dW = dJ_ds * W
    print_matrix(dJ_dW, "dJ/dW = (2g)·W")
    
    # Detailed calculation
    print(f"dJ/dW = 2({dJ_ds}) · [{W[0,0]} {W[0,1]}]")
    print(f"                [{W[1,0]} {W[1,1]}]")
    
    print(f"dJ/dW = 1 · [{W[0,0]} {W[0,1]}] = [{1*W[0,0]} {1*W[0,1]}]")
    print(f"        [{W[1,0]} {W[1,1]}]   [{1*W[1,0]} {1*W[1,1]}]")


def sum_layer():
    """Sum Layer"""
    print("\n5) Sum Layer")
    
    # Parameters from the notes
    a = np.array([4, 1, 5])
    b = np.array([-2, 7, 0])
    print_matrix(a, "a")
    print_matrix(b, "b")
    
    # Forward pass
    o = np.concatenate([a, b])
    print_matrix(o, "o = a + b")  
    
    # Gradient from upstream
    g = np.array([3, -1, 2, -1, 6])
    print_matrix(g, "dJ/do = g")
    
    # Gradients
    dJ_da = g[:len(a)]
    dJ_db = g[len(a):]
    
    print_matrix(dJ_da, "dJ/da = dJ/do")
    print_matrix(dJ_db, "dJ/db = dJ/do")


def step_layer():
    """Step Layer - Gradient descent update"""
    print("\n6) Step Layer")
    
    # Parameters from the notes
    a = np.array([4, 1, 5])
    b = np.array([-2, 7, 0])
    
    # Gradients
    dJ_da = np.array([3, -1, 6])
    dJ_db = np.array([2, -1, 6])
    
    # Learning rate
    lr = 0.1
    
    print_matrix(a, "a")
    print_matrix(dJ_da, "dJ/da")
    
    # Update
    a_new = a - lr * dJ_da
    print(f"a = a - λ·dJ/da, λ = {lr}")
    print(f"a = [{a[0]} {a[1]} {a[2]}] - {lr}·[{dJ_da[0]} {dJ_da[1]} {dJ_da[2]}]")
    print(f"a = [{a[0]} {a[1]} {a[2]}] - [{lr*dJ_da[0]} {lr*dJ_da[1]} {lr*dJ_da[2]}]")
    print_matrix(a_new, "a")
    
    print_matrix(b, "b")
    print_matrix(dJ_db, "dJ/db")
    
    # Update
    b_new = b - lr * dJ_db
    print(f"b = b - λ·dJ/db, λ = {lr}")
    print(f"b = [{b[0]} {b[1]} {b[2]}] - {lr}·[{dJ_db[0]} {dJ_db[1]} {dJ_db[2]}]")
    print(f"b = [{b[0]} {b[1]} {b[2]}] - [{lr*dJ_db[0]} {lr*dJ_db[1]} {lr*dJ_db[2]}]")
    print_matrix(b_new, "b")


def softmax_layer():
    """Softmax Layer with Cross Entropy"""
    print("\nSoftmax Layer (multiple outputs)")
    
    z = np.array([1, 2, 0])
    print_matrix(z, "z")
    
    # Forward pass - Softmax calculation
    exp_z = np.exp(z)
    sum_exp_z = np.sum(exp_z)
    y_hat = exp_z / sum_exp_z
    
    print("Forward pass:")
    print(f"y_hat_i = exp(z_i) / Σ_j exp(z_j)")
    print(f"exp(z) = [exp({z[0]}) exp({z[1]}) exp({z[2]})] = [{exp_z[0]:.4f} {exp_z[1]:.4f} {exp_z[2]:.4f}]")
    print(f"Σ exp(z_j) = {sum_exp_z:.4f}")
    print(f"y_hat = [{exp_z[0]:.4f}/{sum_exp_z:.4f} {exp_z[1]:.4f}/{sum_exp_z:.4f} {exp_z[2]:.4f}/{sum_exp_z:.4f}] = [{y_hat[0]:.4f} {y_hat[1]:.4f} {y_hat[2]:.4f}]")
    
    t = np.array([0, 1, 0])  
    print_matrix(t, "t (true labels)")
    
    # Cross entropy loss fnx
    cross_entropy = -np.sum(t * np.log(y_hat))
    print("\nCross Entropy Loss:")
    print(f"L = -Σ t_i·log(y_hat_i)")
    print(f"L = -({t[0]}·log({y_hat[0]:.4f}) + {t[1]}·log({y_hat[1]:.4f}) + {t[2]}·log({y_hat[2]:.4f}))")
    print(f"L = -{t[1]}·log({y_hat[1]:.4f}) = -{np.log(y_hat[1]):.4f} = {cross_entropy:.4f}")
    
    # Gradients
    dL_dy_hat = -t / y_hat
    dL_dy_hat = np.where(t > 0, dL_dy_hat, 0)  
    
    print("\nGradient of Loss with respect to y_hat:")
    print(f"dL/dy_hat_i = -t_i/y_hat_i (for t_i > 0)")
    print(f"dL/dy_hat = [-{t[0]}/{y_hat[0]:.4f} -{t[1]}/{y_hat[1]:.4f} -{t[2]}/{y_hat[2]:.4f}]")
    print(f"dL/dy_hat = [0 -{t[1]}/{y_hat[1]:.4f} 0] = [0 -{1}/{y_hat[1]:.4f} 0] = [0 -{1/y_hat[1]:.4f} 0]")
    
    # Gradient of softmax
    # For i=j: dy_hat_i/dz_j = y_hat_i * (1 - y_hat_i)
    # For i≠j: dy_hat_i/dz_j = -y_hat_i * y_hat_j
    
    J = np.zeros((len(z), len(z)))
    for i in range(len(z)):
        for j in range(len(z)):
            if i == j:
                J[i, j] = y_hat[i] * (1 - y_hat[i])
            else:
                J[i, j] = -y_hat[i] * y_hat[j]
    
    print("\nsoftmax (dy_hat/dz):")
    print("dy_hat_i/dz_j = y_hat_i * (1 - y_hat_i) for i=j")
    print("dy_hat_i/dz_j = -y_hat_i * y_hat_j for i≠j")
    
    for i in range(len(z)):
        for j in range(len(z)):
            if i == j:
                print(f"dy_hat_{i}/dz_{j} = {y_hat[i]:.4f} * (1 - {y_hat[i]:.4f}) = {J[i,j]:.4f}")
            else:
                print(f"dy_hat_{i}/dz_{j} = -{y_hat[i]:.4f} * {y_hat[j]:.4f} = {J[i,j]:.4f}")
    
    # Full gradient of cross-entropy loss with respect to z
    # Simplified formula: dL/dz_i = y_hat_i - t_i
    dL_dz = y_hat - t
    
    print("\nFinal gradient (combining cross-entropy and softmax):")
    print(f"dL/dz_i = y_hat_i - t_i")
    print(f"dL/dz = [{y_hat[0]:.4f} {y_hat[1]:.4f} {y_hat[2]:.4f}] - [{t[0]} {t[1]} {t[2]}] = [{dL_dz[0]:.4f} {dL_dz[1]:.4f} {dL_dz[2]:.4f}]")



def main():
    linear_layer_case1()
    linear_layer_case2()
    relu_layer_case1()
    relu_layer_case2()
    mse_loss_layer_case1()
    mse_loss_layer_case2()
    frobenius_norm_case1()
    frobenius_norm_case2()
    sum_layer()
    step_layer()
    softmax_layer()


if __name__ == "__main__":
    main()