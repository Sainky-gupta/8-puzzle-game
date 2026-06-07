from flask import Flask, render_template, request, jsonify, send_from_directory
import random
import heapq
from collections import deque
import os
import base64
from PIL import Image
import io
import time

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

GOAL_STATE = (1, 2, 3, 4, 5, 6, 7, 8, 0)

def get_neighbors(state):
    state = list(state)
    zero = state.index(0)
    row, col = divmod(zero, 3)
    moves = []
    directions = [(-1,0,'up'), (1,0,'down'), (0,-1,'left'), (0,1,'right')]
    for dr, dc, name in directions:
        nr, nc = row + dr, col + dc
        if 0 <= nr < 3 and 0 <= nc < 3:
            new_state = state[:]
            new_pos = nr * 3 + nc
            new_state[zero], new_state[new_pos] = new_state[new_pos], new_state[zero]
            moves.append((tuple(new_state), name))
    return moves

def manhattan_distance(state):
    dist = 0
    for i, val in enumerate(state):
        if val != 0:
            goal_row, goal_col = divmod(val - 1, 3)
            curr_row, curr_col = divmod(i, 3)
            dist += abs(goal_row - curr_row) + abs(goal_col - curr_col)
    return dist

def is_solvable(state):
    flat = [x for x in state if x != 0]
    inversions = sum(1 for i in range(len(flat)) for j in range(i+1, len(flat)) if flat[i] > flat[j])
    return inversions % 2 == 0

def shuffle_state():
    state = list(GOAL_STATE)
    for _ in range(200):
        neighbors = get_neighbors(tuple(state))
        state = list(random.choice(neighbors)[0])
    return tuple(state)

def bfs_solve(start):
    if start == GOAL_STATE:
        return [], 0
    queue = deque([(start, [])])
    visited = {start}
    nodes_explored = 0
    while queue:
        state, path = queue.popleft()
        nodes_explored += 1
        for next_state, move in get_neighbors(state):
            if next_state == GOAL_STATE:
                return path + [move], nodes_explored
            if next_state not in visited:
                visited.add(next_state)
                queue.append((next_state, path + [move]))
    return None, nodes_explored

def dfs_solve(start, max_depth=30):
    if start == GOAL_STATE:
        return [], 0
    stack = [(start, [], set([start]))]
    nodes_explored = 0
    best_solution = None
    while stack:
        state, path, visited = stack.pop()
        nodes_explored += 1
        if len(path) >= max_depth:
            continue
        for next_state, move in get_neighbors(state):
            if next_state == GOAL_STATE:
                solution = path + [move]
                if best_solution is None or len(solution) < len(best_solution):
                    best_solution = solution
                continue
            if next_state not in visited:
                new_visited = visited | {next_state}
                stack.append((next_state, path + [move], new_visited))
    return best_solution, nodes_explored

def astar_solve(start):
    if start == GOAL_STATE:
        return [], 0
    h = manhattan_distance(start)
    heap = [(h, 0, start, [])]
    visited = {}
    nodes_explored = 0
    while heap:
        f, g, state, path = heapq.heappop(heap)
        if state in visited and visited[state] <= g:
            continue
        visited[state] = g
        nodes_explored += 1
        if state == GOAL_STATE:
            return path, nodes_explored
        for next_state, move in get_neighbors(state):
            new_g = g + 1
            if next_state not in visited or visited[next_state] > new_g:
                new_h = manhattan_distance(next_state)
                heapq.heappush(heap, (new_g + new_h, new_g, next_state, path + [move]))
    return None, nodes_explored

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/new_puzzle', methods=['GET'])
def new_puzzle():
    state = shuffle_state()
    return jsonify({'state': list(state), 'goal': list(GOAL_STATE)})

@app.route('/api/solve', methods=['POST'])
def solve():
    data = request.json
    state = tuple(data['state'])
    algorithm = data['algorithm']
    
    start_time = time.time()
    
    if algorithm == 'bfs':
        solution, nodes = bfs_solve(state)
    elif algorithm == 'dfs':
        solution, nodes = dfs_solve(state)
    elif algorithm == 'astar':
        solution, nodes = astar_solve(state)
    else:
        return jsonify({'error': 'Unknown algorithm'}), 400
    
    elapsed = round((time.time() - start_time) * 1000, 2)
    
    if solution is None:
        return jsonify({'error': 'No solution found', 'nodes': nodes})
    
    # Generate all states along the solution path
    states = [list(state)]
    current = list(state)
    for move in solution:
        zero = current.index(0)
        row, col = divmod(zero, 3)
        move_map = {'up': (-1,0), 'down': (1,0), 'left': (0,-1), 'right': (0,1)}
        dr, dc = move_map[move]
        nr, nc = row + dr, col + dc
        new_pos = nr * 3 + nc
        current[zero], current[new_pos] = current[new_pos], current[zero]
        states.append(current[:])
    
    return jsonify({
        'solution': solution,
        'states': states,
        'moves': len(solution),
        'nodes_explored': nodes,
        'time_ms': elapsed
    })

@app.route('/api/upload_image', methods=['POST'])
def upload_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image'}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    img = Image.open(file.stream).convert('RGB')
    size = min(img.width, img.height)
    left = (img.width - size) // 2
    top = (img.height - size) // 2
    img = img.crop((left, top, left + size, top + size))
    img = img.resize((300, 300), Image.LANCZOS)
    
    tile_size = 100
    tiles = []
    for row in range(3):
        for col in range(3):
            tile = img.crop((col*tile_size, row*tile_size, (col+1)*tile_size, (row+1)*tile_size))
            buffered = io.BytesIO()
            tile.save(buffered, format='JPEG', quality=85)
            b64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
            tiles.append(f'data:image/jpeg;base64,{b64}')
    
    return jsonify({'tiles': tiles})

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True, port=5000)
