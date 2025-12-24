"""
Desert Ant Navigation Simulation€
Modeling Path Integration (Dead Reckoning) Behavior
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, Wedge
import random

class DesertAnt:
    """Simulates a desert ant using path integration for navigation"""
    
    def __init__(self, home_position=(0, 0)):
        # Position tracking
        self.home = np.array(home_position, dtype=float)
        self.current_position = np.array(home_position, dtype=float)
        
        # Path integration variables (like ant's internal odometer)
        self.outbound_path = []  # Stores the outward journey
        self.return_path = []    # Stores the return path
        self.home_vector = np.array([0.0, 0.0])  # Vector pointing home
        
        # Navigation parameters
        self.step_size = 0.1
        self.max_forage_distance = 5.0
        self.food_found = False
        self.returning_home = False
        
        # Simulated sun position (for celestial compass)
        self.sun_angle = 45  # degrees from north
        self.sun_position = np.array([np.cos(np.radians(self.sun_angle)), 
                                      np.sin(np.radians(self.sun_angle))])
    
    def get_sun_based_direction(self, intended_angle):
        """Uses sun as reference for direction (simplified celestial compass)"""
        # In real ants: Maintain constant angle relative to sun
        # Here we simulate by adjusting direction relative to sun position
        sun_reference = intended_angle + self.sun_angle
        return np.array([np.cos(np.radians(sun_reference)), 
                         np.sin(np.radians(sun_reference))])
    
    def forage_search(self):
        """Ant's outward search for food (random walk with bias)"""
        if self.food_found or self.returning_home:
            return
            
        # 70% chance: continue current direction
        # 30% chance: random turn (exploration)
        if random.random() < 0.7 and len(self.outbound_path) > 1:
            # Continue previous direction
            prev_dir = self.outbound_path[-1] - self.outbound_path[-2]
            direction = prev_dir / np.linalg.norm(prev_dir)
        else:
            # Random exploration (biased toward new areas)
            angle = random.uniform(0, 2*np.pi)
            direction = np.array([np.cos(angle), np.sin(angle)])
        
        # Apply movement
        new_position = self.current_position + direction * self.step_size
        
        # Check if food found (random chance based on distance from home)
        distance_from_home = np.linalg.norm(new_position - self.home)
        food_probability = min(0.01 * distance_from_home, 0.3)
        
        if random.random() < food_probability and distance_from_home > 2.0:
            self.food_found = True
            print(f"🍗 Food found at position: {new_position}")
            print(f"📏 Distance from home: {distance_from_home:.2f}")
            
            # Calculate home vector (path integration result)
            self.home_vector = self.home - new_position
            self.returning_home = True
        
        # Update position and path
        self.current_position = new_position
        self.outbound_path.append(new_position.copy())
        
        # Prevent wandering too far
        if distance_from_home > self.max_forage_distance:
            self.returning_home = True
            self.home_vector = self.home - self.current_position
    
    def return_home(self):
        """Ant returns home using path integration (home vector)"""
        if not self.returning_home:
            return
            
        # Normalize home vector and move toward home
        home_direction = self.home_vector / np.linalg.norm(self.home_vector)
        
        # Add small error (simulating navigation imperfections)
        error_angle = np.radians(random.uniform(-5, 5))
        rotation_matrix = np.array([
            [np.cos(error_angle), -np.sin(error_angle)],
            [np.sin(error_angle), np.cos(error_angle)]
        ])
        home_direction = rotation_matrix @ home_direction
        
        # Move toward home
        self.current_position += home_direction * self.step_size
        self.return_path.append(self.current_position.copy())
        
        # Check if home reached
        if np.linalg.norm(self.current_position - self.home) < 0.2:
            print("🏠 Home reached successfully!")
            self.returning_home = False
    
    def update(self):
        """Update ant state for one time step"""
        if not self.returning_home:
            self.forage_search()
        else:
            self.return_home()
        
        return self.current_position
    
    def get_path_integration_error(self):
        """Calculate error in path integration"""
        if not self.food_found:
            return None
        
        # Actual displacement from food to home
        actual_vector = self.home - self.outbound_path[-1]
        
        # Error between actual and computed home vector
        error = np.linalg.norm(self.home_vector - actual_vector)
        angle_error = np.degrees(np.arccos(
            np.dot(self.home_vector, actual_vector) / 
            (np.linalg.norm(self.home_vector) * np.linalg.norm(actual_vector))
        ))
        
        return error, angle_error

def run_simulation(num_steps=1000):
    """Run complete simulation with visualization"""
    print("=" * 60)
    print("DESERT ANT NAVIGATION SIMULATION")
    print("Modeling Path Integration (Dead Reckoning)")
    print("=" * 60)
    
    # Initialize ant
    ant = DesertAnt(home_position=(0, 0))
    
    # Simulation loop
    positions = []
    for step in range(num_steps):
        pos = ant.update()
        positions.append(pos.copy())
        
        # Progress indicator
        if step % 100 == 0:
            dist = np.linalg.norm(pos - ant.home)
            status = "FORAGING" if not ant.returning_home else "RETURNING HOME"
            print(f"Step {step:4d}: Position [{pos[0]:6.2f}, {pos[1]:6.2f}], "
                  f"Distance from home: {dist:6.2f}, Status: {status}")
    
    # Calculate statistics
    if ant.food_found:
        error, angle_error = ant.get_path_integration_error()
        print(f"\n📊 NAVIGATION PERFORMANCE")
        print(f"Path Integration Error: {error:.4f} units")
        print(f"Angular Error: {angle_error:.2f}°")
        
        # Efficiency metrics
        outbound_length = sum(np.linalg.norm(ant.outbound_path[i] - ant.outbound_path[i-1]) 
                            for i in range(1, len(ant.outbound_path)))
        return_length = sum(np.linalg.norm(ant.return_path[i] - ant.return_path[i-1]) 
                          for i in range(1, len(ant.return_path)))
        direct_distance = np.linalg.norm(ant.outbound_path[-1] - ant.home)
        
        print(f"\n📏 PATH EFFICIENCY")
        print(f"Outbound path length: {outbound_length:.2f}")
        print(f"Return path length: {return_length:.2f}")
        print(f"Direct distance: {direct_distance:.2f}")
        print(f"Efficiency (direct/return): {(direct_distance/return_length)*100:.1f}%")
    
    return ant, positions

def visualize_simulation(ant, positions):
    """Create visualization of the ant's journey"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Convert to arrays for plotting
    positions = np.array(positions)
    outbound = np.array(ant.outbound_path) if ant.outbound_path else np.array([])
    return_path = np.array(ant.return_path) if ant.return_path else np.array([])
    
    # 1. Complete Trajectory Plot
    ax1 = axes[0, 0]
    ax1.plot(positions[:, 0], positions[:, 1], 'b-', alpha=0.3, label='Full Path')
    
    if len(outbound) > 0:
        ax1.plot(outbound[:, 0], outbound[:, 1], 'g-', linewidth=2, label='Outbound')
    
    if len(return_path) > 0:
        ax1.plot(return_path[:, 0], return_path[:, 1], 'r-', linewidth=2, label='Return')
    
    # Mark key points
    ax1.plot(ant.home[0], ant.home[1], 'ko', markersize=10, label='Home/Nest')
    
    if ant.food_found and len(outbound) > 0:
        ax1.plot(outbound[-1, 0], outbound[-1, 1], 'yo', 
                markersize=12, markerfacecolor='yellow', label='Food')
        
        # Plot home vector
        ax1.arrow(outbound[-1, 0], outbound[-1, 1],
                 ant.home_vector[0], ant.home_vector[1],
                 head_width=0.2, head_length=0.3, fc='purple', ec='purple',
                 linestyle='--', alpha=0.7, label='Home Vector')
    
    ax1.set_xlabel('X Position')
    ax1.set_ylabel('Y Position')
    ax1.set_title('Desert Ant Navigation Path')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.axis('equal')
    
    # 2. Distance from Home Over Time
    ax2 = axes[0, 1]
    distances = [np.linalg.norm(pos - ant.home) for pos in positions]
    ax2.plot(distances, 'b-', linewidth=2)
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Distance from Home')
    ax2.set_title('Distance from Home Over Time')
    ax2.grid(True, alpha=0.3)
    
    # Highlight foraging and return phases
    if ant.food_found:
        food_step = len(outbound)
        ax2.axvline(x=food_step, color='red', linestyle='--', alpha=0.5)
        ax2.text(food_step, max(distances)*0.9, 'Food Found', 
                rotation=90, va='top', ha='right')
    
    # 3. Phase Space Plot (Position vs Velocity)
    ax3 = axes[1, 0]
    if len(positions) > 1:
        velocities = np.diff(positions, axis=0)
        speed = np.linalg.norm(velocities, axis=1)
        ax3.plot(positions[:-1, 0], speed, 'b.', alpha=0.5)
        ax3.set_xlabel('X Position')
        ax3.set_ylabel('Speed')
        ax3.set_title('Phase Space: Position vs Speed')
        ax3.grid(True, alpha=0.3)
    
    # 4. Direction Histogram
    ax4 = axes[1, 1]
    if len(positions) > 1:
        directions = []
        for i in range(1, len(positions)):
            dx = positions[i, 0] - positions[i-1, 0]
            dy = positions[i, 1] - positions[i-1, 1]
            angle = np.degrees(np.arctan2(dy, dx)) % 360
            directions.append(angle)
        
        ax4.hist(directions, bins=36, range=(0, 360), 
                edgecolor='black', alpha=0.7)
        ax4.set_xlabel('Movement Direction (degrees)')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Distribution of Movement Directions')
        ax4.grid(True, alpha=0.3)
    
    plt.suptitle('Desert Ant Navigation Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('ant_navigation_simulation.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return fig

def create_animation(ant, positions):
    """Create animated visualization"""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Setup plot
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_title('Desert Ant Navigation Simulation (Live)')
    ax.grid(True, alpha=0.3)
    
    # Plot elements
    home_marker, = ax.plot([], [], 'ko', markersize=15, label='Home')
    ant_marker, = ax.plot([], [], 'ro', markersize=10, label='Ant')
    path_line, = ax.plot([], [], 'b-', alpha=0.5, linewidth=1)
    
    # Sun representation
    sun = Wedge((4, 4), 0.5, 0, 360, color='yellow', alpha=0.7)
    ax.add_patch(sun)
    ax.text(4, 4.7, 'Sun', ha='center', fontsize=10)
    
    # Status text
    status_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, 
                         va='top', fontsize=10, 
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Convert to arrays
    positions = np.array(positions)
    outbound = np.array(ant.outbound_path) if ant.outbound_path else np.array([])
    
    def init():
        home_marker.set_data([ant.home[0]], [ant.home[1]])
        ant_marker.set_data([], [])
        path_line.set_data([], [])
        status_text.set_text('Initializing...')
        return home_marker, ant_marker, path_line, status_text
    
    def animate(i):
        # Update ant position
        if i < len(positions):
            ant_marker.set_data([positions[i, 0]], [positions[i, 1]])
            
            # Update path
            path_line.set_data(positions[:i+1, 0], positions[:i+1, 1])
            
            # Update status
            dist = np.linalg.norm(positions[i] - ant.home)
            if i < len(outbound):
                status = "FORAGING SEARCH"
            elif ant.returning_home:
                status = "RETURNING HOME (Path Integration)"
            else:
                status = "COMPLETE"
            
            status_text.set_text(f'Step: {i}\nStatus: {status}\n'
                               f'Distance from home: {dist:.2f}')
        
        return home_marker, ant_marker, path_line, status_text
    
    # Create animation
    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                 frames=len(positions), interval=50, 
                                 blit=True, repeat=False)
    
    # Save animation
    try:
        print("\n🎬 Creating animation...")
        anim.save('ant_navigation_animation.gif', writer='pillow', fps=20, dpi=100)
        print("✅ Animation saved as 'ant_navigation_animation.gif'")
    except:
        print("⚠️ Could not save animation, showing live preview instead")
    
    plt.legend()
    plt.show()
    
    return anim

# Run the complete simulation
if __name__ == "__main__":
    print("🚀 Starting Desert Ant Navigation Simulation...\n")
    
    # Run simulation
    ant, positions = run_simulation(num_steps=800)
    
    # Create visualizations
    print("\n📈 Generating visualizations...")
    fig = visualize_simulation(ant, positions)
    
    # Create animation
    print("\n🎥 Creating navigation animation...")
    anim = create_animation(ant, positions)
    
    print("\n" + "=" * 60)
    print("SIMULATION COMPLETE")
    print("=" * 60)
    print("\n📁 Generated Files:")