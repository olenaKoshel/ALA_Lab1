import numpy as np
import matplotlib.pyplot as plt

lynx = np.array([
    [209.70, 157.63, 118.82, 80.95, 43.08, 20.36, -4.26, 2.37, -20.36, -39.29,
     -21.30, -50.65, -39.29, -55.38, -100.83, -149.11, -172.78, -189.82, -192.66,
     -181.30, -168.05, -184.14, -186.98, -183.20, -208.76, -197.40, -182.25, -203.08,
     -172.78, -131.12, -101.78, -74.32, -110.30, -143.43, -161.42, -282.60, -388.64,
     -370.65, -339.41, 18.46, 345.09, 359.29, 367.81, 346.98, 363.08, 357.40, 348.88,
     336.57, 290.18, 240.00, 258.93, 257.99, 252.31, 256.09, 247.57, 230.53, 194.56,
     160.47, 120.71, 165.21, 201.18, 183.20, 221.07, 253.25, 222.01, 251.36, 262.72,
     234.32, 214.44, 202.13, 220.12, 234.32, 240.00, 232.43],
    [368.42, 332.16, 284.21, 224.56, 244.44, 266.67, 293.57, 263.16, 292.40, 299.42,
     259.65, 267.84, 242.11, 240.94, 300.58, 345.03, 361.40, 300.58, 225.73, 145.03,
     104.09, 66.67, 31.58, 3.51, -4.68, -29.24, -44.44, -43.27, -92.40, -126.32,
     -147.37, -163.74, -224.56, -287.72, -240.94, -221.05, -205.85, -301.75, -397.66,
     -397.66, -400.00, -378.95, -342.69, -362.57, -302.92, -243.27, -266.67, -201.17,
     -135.67, -118.13, -164.91, -228.07, -271.35, -333.33, -359.06, -307.60, -238.60,
     -181.29, -149.71, -132.16, -100.58, -99.42, -73.68, -24.56, -23.39, -1.17, 24.56,
     25.73, 42.11, 60.82, 101.75, 160.23, 230.41, 316.96]
])

def stretch(X, a, b):
    A = np.array([[a, 0], [0, b]])
    return A @ X.copy(), A


def shear(X, a, b):
    A = np.array([[1, a], [b, 1]])
    return A @ X.copy(), A


def reflection(X, a, b):
    A = (1 / (a**2 + b**2)) * np.array([[a**2 - b**2, 2*a*b], 
                                         [2*a*b, b**2 - a**2]])
    return A @ X.copy(), A


def rotation(X, theta):
    A = np.array([[np.cos(theta), -np.sin(theta)], 
                  [np.sin(theta), np.cos(theta)]])
    return A @ X.copy(), A


def plot_2d(X, title):
    plt.figure(figsize=(6, 6))
    plt.plot(X[0, :], X[1, :], 'o-', markersize=1, linewidth=0.5)
    plt.fill(X[0, :], X[1, :], alpha=0.3)
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.title(title)
    plt.show()

print("TASK 1====")

plot_2d(lynx, "Original")

result, matrix = stretch(lynx, 1.5, 0.7)
print("\nStretch matrix:\n", matrix)
plot_2d(result, "Stretch (1.5, 0.7)")

result, matrix = shear(lynx, 0.5, 0)
print("\nShear matrix:\n", matrix)
plot_2d(result, "Shear (0.5, 0)")

result, matrix = reflection(lynx, 1, 1)
print("\nReflection matrix:\n", matrix)
plot_2d(result, "Reflection (y=x)")

result, matrix = rotation(lynx, np.radians(45))
print("\nRotation matrix:\n", matrix)
plot_2d(result, "Rotation (45°)")

print("TASK 2====")

S = np.array([[1.5, 0], [0, 0.7]])
H = np.array([[1, 0.5], [0, 1]])
R = np.array([[np.cos(np.radians(30)), -np.sin(np.radians(30))],
              [np.sin(np.radians(30)), np.cos(np.radians(30))]])

#S - H- R
M1 = R @ H @ S
result1 = M1 @ lynx.copy()
print("\nOrder 1 (S->H->R):\n", M1)
plot_2d(result1, "Order 1: Stretch->Shear->Rotation")

# R - S - H
M2 = H @ S @ R
result2 = M2 @ lynx.copy()
print("\nOrder 2 (R->S->H):\n", M2)
plot_2d(result2, "Order 2: Rotation->Stretch->Shear")

# H - R -S
M3 = S @ R @ H
result3 = M3 @ lynx.copy()
print("\nOrder 3 (H->R->S):\n", M3)
plot_2d(result3, "Order 3: Shear->Rotation->Stretch")

print("\nВисновок: порядок має значення")
print("M1 == M2?", np.allclose(M1, M2))

print("TASK 3 і 4 (3D)====")

def rotate_xy(X, theta):
    A = np.array([[np.cos(theta), -np.sin(theta), 0],
                  [np.sin(theta), np.cos(theta), 0],
                  [0, 0, 1]])
    return (A @ X.T).T, A


def rotate_yz(X, theta):
    A = np.array([[1, 0, 0],
                  [0, np.cos(theta), -np.sin(theta)],
                  [0, np.sin(theta), np.cos(theta)]])
    return (A @ X.T).T, A


def rotate_xz(X, theta):
    A = np.array([[np.cos(theta), 0, np.sin(theta)],
                  [0, 1, 0],
                  [-np.sin(theta), 0, np.cos(theta)]])
    return (A @ X.T).T, A


def read_off(filename):
    with open(filename, 'r') as f:
        if 'OFF' != f.readline().strip():
            raise ValueError('Not OFF')
        n_verts, n_faces, _ = map(int, f.readline().strip().split())
        verts = [list(map(float, f.readline().strip().split())) for _ in range(n_verts)]
        faces = [list(map(int, f.readline().strip().split()))[1:] for _ in range(n_faces)]
    return np.array(verts), faces


def plot_3d(vertices, faces, title):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    mesh = Poly3DCollection([vertices[face] for face in faces], 
                           alpha=0.3, edgecolor='k', linewidths=0.5)
    ax.add_collection3d(mesh)
    ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], s=1, c='r')
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    plt.show()

vertices, faces = read_off('/Users/olenakoshel/Downloads/archive/ModelNet40/airplane/train/airplane_0002.off')
plot_3d(vertices, faces, "Original")

result, Rx = rotate_yz(vertices, np.radians(45))
print("\nRotate X matrix:\n", Rx)
plot_3d(result, faces, "Rotation 45° about X")

result, Ry = rotate_xz(vertices, np.radians(45))
print("\nRotate Y matrix:\n", Ry)
plot_3d(result, faces, "Rotation 45° about Y")

result, Rz = rotate_xy(vertices, np.radians(45))
print("\nRotate Z matrix:\n", Rz)
plot_3d(result, faces, "Rotation 45° about Z")

combined = Rz @ Ry @ Rx
result = (combined @ vertices.T).T
print("\nCombined matrix:\n", combined)
print("det =", np.linalg.det(combined))
plot_3d(result, faces, "Combined Rotations")
