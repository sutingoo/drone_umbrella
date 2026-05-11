import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Wrench
from nav_msgs.msg import Odometry
import numpy as np
import osqp
from scipy import sparse

class MPCController(Node):
    def __init__(self):
        super().__init__('mpc_node')
        
        # 1. Publicador: Envía los comandos de fuerza y torque a Gazebo
        self.force_pub = self.create_publisher(Wrench, '/drone/cmd_force', 10)
        
        # 2. Suscriptor: Lee el estado actual
        self.odom_sub = self.create_subscription(Odometry, '/drone/odom', self.odom_callback, 10)
        
        # 3. Lazo de Control a 50 Hz (0.02 segundos)
        self.timer = self.create_timer(0.02, self.solve_mpc_and_publish)
        
        # Variables de estado
        self.current_state = np.zeros(12)
        self.current_state_compact = np.zeros(6) # [z, vz, pitch, q, roll, p]
        
        # Parámetros físicos
        self.mass = 1.8 
        self.gravity = 9.81
        
        # Inicializar el MPC
        self.setup_mpc()
        
        self.get_logger().info("Nodo MPC Inicializado. Lazo de control activo a 50Hz.")

    def setup_mpc(self):
        # 1. Parámetros del sistema
        m = self.mass
        Ix, Iy, Iz = 0.015, 0.015, 0.025 
        dt = 0.02 
        self.N = 10 # Horizonte de predicción (0.2s)
        nx = 6 # Estados
        nu = 3 # Entradas (Fz, Ty, Tx)

        self.Ad = sparse.csc_matrix([
            [1, dt, 0, 0, 0, 0],
            [0, 1,  0, 0, 0, 0],
            [0, 0,  1, dt,0, 0],
            [0, 0,  0, 1, 0, 0],
            [0, 0,  0, 0, 1, dt],
            [0, 0,  0, 0, 0, 1]
        ])
        self.Bd = sparse.csc_matrix([
            [0,      0,    0],
            [dt/m,   0,    0],
            [0,      0,    0],
            [0,    dt/Iy,  0],
            [0,      0,    0],
            [0,      0,  dt/Ix]
        ])

        self.Q = sparse.diags([100.0, 10.0, 50.0, 5.0, 50.0, 5.0])
        self.R = sparse.diags([0.1, 0.1, 0.1])
        
        # 4. Formulación del problema QP
        # Matriz P (Costo cuadrático)
        P = sparse.block_diag([sparse.kron(sparse.eye(self.N), self.Q), self.Q, 
                               sparse.kron(sparse.eye(self.N), self.R)]).tocsc()
        
        # Matriz A_osqp (Restricciones de dinámica)
        Ax = sparse.kron(sparse.eye(self.N + 1), -sparse.eye(nx)) + \
             sparse.kron(sparse.eye(self.N + 1, k=-1), self.Ad)
        Bu = sparse.kron(sparse.vstack([sparse.csc_matrix((1, self.N)), 
                                        sparse.eye(self.N)]), self.Bd)
        A_osqp = sparse.hstack([Ax, Bu]).tocsc()
        
        # Vectores l y u (Límites)
        self.l = np.zeros((self.N + 1) * nx)
        self.u = np.zeros((self.N + 1) * nx)
        
        # Vector q (Costo lineal - se actualiza en el timer)
        self.q = np.zeros((self.N + 1) * nx + self.N * nu)

        # 5. Configuración del Solver
        self.prob = osqp.OSQP()
        self.prob.setup(P=P, q=self.q, A=A_osqp, l=self.l, u=self.u, warm_start=True, verbose=False)

    def odom_callback(self, msg):
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        quat = [ori.x, ori.y, ori.z, ori.w]
        roll, pitch, yaw = euler_from_quaternion(quat)
        
        vel = msg.twist.twist.linear
        ang_vel = msg.twist.twist.angular
        
        # Estado compacto para el solver (z, vz, pitch, q, roll, p)
        self.current_state_compact = np.array([
            pos.z, vel.z, pitch, ang_vel.y, roll, ang_vel.x
        ])

    def solve_mpc_and_publish(self):
        # 1. Definir objetivo (Z = 2.0 metros)
        target_state = np.array([2.0, 0, 0, 0, 0, 0])
        nx = 6
        nu = 3
        
        # 2. Actualizar vector q para minimizar error respecto al target
        # q = -diag(Q) * x_ref
        for i in range(self.N + 1):
            self.q[i*nx:(i+1)*nx] = -self.Q.dot(target_state)
        
        # 3. Actualizar condición inicial (x0 = current_state)
        self.l[:nx] = -self.current_state_compact
        self.u[:nx] = -self.current_state_compact
        
        # 4. Resolver
        self.prob.update(q=self.q, l=self.l, u=self.u)
        res = self.prob.solve()
        
        # Valores por defecto (Hover)
        thrust_z = self.mass * self.gravity
        torque_x = 0.0
        torque_y = 0.0

        # 5. Si hay solución, aplicar el primer paso del horizonte
        if res.info.status == 'solved':
            # Las entradas u están al final del vector x de OSQP
            ctrl_idx = (self.N + 1) * nx
            u_optimal = res.x[ctrl_idx:ctrl_idx + nu]
            
            thrust_z += u_optimal[0]
            torque_y = u_optimal[1]
            torque_x = u_optimal[2]
        else:
            self.get_logger().warn("Solver no encontró solución. Usando Hover de emergencia.")

        # 6. Publicar mensaje
        cmd_msg = Wrench()
        cmd_msg.force.z = float(thrust_z)
        cmd_msg.torque.x = float(torque_x)
        cmd_msg.torque.y = float(torque_y)
        cmd_msg.torque.z = 0.0 # Yaw se mantiene estable por ahora
        
        self.force_pub.publish(cmd_msg)

def euler_from_quaternion(quaternion):
    x, y, z, w = quaternion
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw

def main(args=None):
    rclpy.init(args=args)
    node = MPCController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
