import pygame
import random
import math
import pickle
import os
from dataclasses import dataclass

# =========================================================
# CONFIG (layout)
# =========================================================
FLOORS = 5
ROOMS_PER_FLOOR = 7    
ELEVATOR_COL = 3

# Window
WIDTH, HEIGHT = 1300, 760
FPS = 60

# Layout
HOTEL_X, HOTEL_Y = 20, 80
HOTEL_W, HOTEL_H = 880, 640
PANEL_X = 920
TABLE_GAP = 18 

FLOOR_H = HOTEL_H // FLOORS
CELL_W = HOTEL_W // ROOMS_PER_FLOOR

# Q-learning
ACTIONS = ["UP", "RIGHT", "DOWN", "LEFT"]
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3

GAMMA = 0.95
EPSILON = 0.10
TRAIN_EPISODES_PER_CLICK = 10000
MAX_STEPS_PER_EPISODE = 250

GOAL_REWARD = 100
MOVE_REWARD = -1
INVALID_REWARD = -10

SAVE_PATH = "q_concierge_qtable.pkl"

# Colors (your palette)
C_BG_SKY      = (135, 206, 235)
C_GROUND      = (80, 80, 80)
C_WALL        = (253, 245, 230)
C_DOOR        = (139, 69, 19)
C_DOOR_TRIM   = (255, 228, 196)
C_ELEVATOR_BG = (100, 110, 120)
C_GLASS       = (200, 230, 255)
C_CABLES      = (60, 60, 60)
C_UI_BG       = (235, 240, 250)
C_BTN_TRAIN   = (59, 130, 246)
C_BTN_TRAIN_H = (37, 99, 235)
C_BTN_BACK    = (100, 116, 139)
C_BTN_BACK_H  = (71, 85, 105)
C_BTN_EXIT    = (239, 68, 68)
C_BTN_EXIT_H  = (220, 38, 38)
C_BTN_NEW     = (240, 200, 80)
C_BTN_AUTO    = (220, 225, 230)
C_BTN_NEW_H = (220, 180, 60)
C_BTN_ORANGE   = (255, 140, 0)
C_BTN_ORANGE_H = (200, 100, 0)
C_BTN_GREEN    = (46, 204, 113)
C_BTN_GREEN_H  = (39, 174, 96)

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED   = (255, 60, 60)
GREEN = (50, 205, 50)
GOLD  = (255, 215, 0)

# =========================================================
# STATE / ENVIRONMENT (positions + elevator rule)
# =========================================================
NUM_POS = FLOORS * ROOMS_PER_FLOOR

ROOM_POSITIONS = [f * ROOMS_PER_FLOOR + r
                  for f in range(FLOORS)
                  for r in range(ROOMS_PER_FLOOR)
                  if r != ELEVATOR_COL]

def state_from_pos(floor: int, col: int) -> int:
    return floor * ROOMS_PER_FLOOR + col

def pos_from_state(pos_state: int):
    return pos_state // ROOMS_PER_FLOOR, pos_state % ROOMS_PER_FLOOR

def valid_actions_pos(pos_state: int):
    f, r = pos_from_state(pos_state)
    acts = []
    # horizontal always allowed inside bounds
    if r > 0: acts.append(LEFT)
    if r < ROOMS_PER_FLOOR - 1: acts.append(RIGHT)

    # vertical only allowed inside elevator column
    if r == ELEVATOR_COL:
        if f > 0: acts.append(UP)
        if f < FLOORS - 1: acts.append(DOWN)
    return acts

def step_pos(pos_state: int, action: int) -> int:
    f, r = pos_from_state(pos_state)
    if action == UP: f -= 1
    elif action == DOWN: f += 1
    elif action == LEFT: r -= 1
    elif action == RIGHT: r += 1
    f = max(0, min(f, FLOORS - 1))
    r = max(0, min(r, ROOMS_PER_FLOOR - 1))
    return state_from_pos(f, r)

def constrained_distance(server_pos: int, goal_pos: int) -> int:
    sf, sr = pos_from_state(server_pos)
    gf, gr = pos_from_state(goal_pos)
    if server_pos == goal_pos:
        return 0
    if sf == gf:
        return abs(sr - gr)
    return abs(sr - ELEVATOR_COL) + abs(sf - gf) + abs(gr - ELEVATOR_COL)

# =========================================================
# UNIVERSAL (B) STATE: (server_pos, goal_pos)
# =========================================================
NUM_STATES = NUM_POS * NUM_POS

def encode(server_pos: int, goal_pos: int) -> int:
    return server_pos * NUM_POS + goal_pos

def decode(state_idx: int):
    return state_idx // NUM_POS, state_idx % NUM_POS

# =========================================================
# R MATRIX (Instructor-style: environment knows R)
# =========================================================
def build_R_universal():
    R = [[INVALID_REWARD for _ in ACTIONS] for _ in range(NUM_STATES)]
    for server_pos in range(NUM_POS):
        for goal_pos in range(NUM_POS):
            s_idx = encode(server_pos, goal_pos)

            if server_pos == goal_pos:
                continue

            d0 = constrained_distance(server_pos, goal_pos)
            for a in valid_actions_pos(server_pos):
                next_pos = step_pos(server_pos, a)

                if next_pos == goal_pos:
                    R[s_idx][a] = GOAL_REWARD
                else:
                    d1 = constrained_distance(next_pos, goal_pos)

                    # base step penalty
                    reward = MOVE_REWARD

                    # shaping: penalize moves that don't reduce distance
                    if d1 > d0:
                        reward -= 3   # -4 total
                    elif d1 == d0:
                        reward -= 1   # -2 total
                    # else: keep -1

                    R[s_idx][a] = reward
    return R

# =========================================================
# Q LEARNING (Instructor-style update)
# =========================================================
def init_Q():
    return [[0.0 for _ in ACTIONS] for _ in range(NUM_STATES)]

def greedy_action(Q, server_pos: int, goal_pos: int) -> int:
    s_idx = encode(server_pos, goal_pos)
    acts = valid_actions_pos(server_pos)

    # If untrained here, choose by distance heuristic (still AI, not manual)
    if all(Q[s_idx][a] == 0 for a in acts):
        best_a = acts[0]
        best_d = constrained_distance(step_pos(server_pos, best_a), goal_pos)
        for a in acts[1:]:
            d = constrained_distance(step_pos(server_pos, a), goal_pos)
            if d < best_d:
                best_d = d
                best_a = a
        return best_a

    best_q = max(Q[s_idx][a] for a in acts)
    best_candidates = [a for a in acts if abs(Q[s_idx][a] - best_q) < 1e-9]
    if len(best_candidates) == 1:
        return best_candidates[0]

    # tie-break: pick the action that reduces distance the most
    best_a = best_candidates[0]
    best_d = constrained_distance(step_pos(server_pos, best_a), goal_pos)
    for a in best_candidates[1:]:
        d = constrained_distance(step_pos(server_pos, a), goal_pos)
        if d < best_d:
            best_d = d
            best_a = a
    return best_a

def train_batch(Q, R, episodes: int, epsilon: float = EPSILON):
    for _ in range(episodes):
        goal_pos = random.choice(ROOM_POSITIONS)
        server_pos = random.randint(0, NUM_POS - 1)
        while server_pos == goal_pos:
            server_pos = random.randint(0, NUM_POS - 1)

        for _step in range(MAX_STEPS_PER_EPISODE):
            if server_pos == goal_pos:
                break

            s_idx = encode(server_pos, goal_pos)
            acts = valid_actions_pos(server_pos)
            if not acts:
                break

            # epsilon-greedy exploration
            if random.random() < epsilon:
                a = random.choice(acts)
            else:
                a = greedy_action(Q, server_pos, goal_pos)

            next_pos = step_pos(server_pos, a)
            next_idx = encode(next_pos, goal_pos)

            if next_pos == goal_pos:
                max_next = 0.0
            else:
                next_acts = valid_actions_pos(next_pos)
                max_next = max(Q[next_idx][na] for na in next_acts) if next_acts else 0.0

            # Instructor style update (no alpha)
            Q[s_idx][a] = R[s_idx][a] + GAMMA * max_next
            server_pos = next_pos

# =========================================================
# SAVE / LOAD
# =========================================================
def save_Q(Q, episodes_trained: int, path: str = SAVE_PATH):
    payload = {
        "floors": FLOORS,
        "rooms_per_floor": ROOMS_PER_FLOOR,
        "elevator_col": ELEVATOR_COL,
        "gamma": GAMMA,
        "epsilon": EPSILON,
        "episodes_trained": episodes_trained,
        "Q": Q,
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)

def load_Q(path: str = SAVE_PATH):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        payload = pickle.load(f)

    # compatibility check
    if (payload.get("floors") != FLOORS or
        payload.get("rooms_per_floor") != ROOMS_PER_FLOOR or
        payload.get("elevator_col") != ELEVATOR_COL):
        return ("incompatible", payload)

    return payload

# =========================================================
# PYGAME
# =========================================================
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("RoomDash")
clock = pygame.time.Clock()

FONT_TITLE = pygame.font.SysFont("comicsansms", 40, bold=True)
FONT_SUB   = pygame.font.SysFont("arial", 20, bold=True)
FONT_UI    = pygame.font.SysFont("arial", 16, bold=True)
FONT_TABLE = pygame.font.SysFont("consolas", 14)
FONT_MSG   = pygame.font.SysFont("arial", 18, bold=True)

#ADDED
FONT_UI_SMALL = pygame.font.SysFont("arial", 14, bold=True)
FONT_UI_TINY  = pygame.font.SysFont("arial", 12, bold=True)
FONT_MSG_SMALL = pygame.font.SysFont("arial", 16, bold=True)

#ADDED
def wrap_text(text, font, max_width):
    words = text.split(" ")
    lines = []
    current = ""
    for w in words:
        test = current + (" " if current else "") + w
        if font.size(test)[0] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = w
    if current:
        lines.append(current)
    return lines

# =========================================================
# DRAWING
# =========================================================
def draw_background():
    screen.fill(C_BG_SKY)
    pygame.draw.rect(screen, C_GROUND, (0, HOTEL_Y + HOTEL_H, WIDTH, HEIGHT - (HOTEL_Y + HOTEL_H)))

def draw_titles():
    t_text = "RoomDash"
    t_shadow = FONT_TITLE.render(t_text, True, (100, 100, 140))
    t_main   = FONT_TITLE.render(t_text, True, WHITE)
    
    s_text = "(Hotel Service)"
    s_surf = FONT_SUB.render(s_text, True, WHITE)

    gap = 15
    total_width = t_main.get_width() + gap + s_surf.get_width()
    
    start_x = HOTEL_X + (HOTEL_W - total_width) // 2
    
    screen.blit(t_shadow, (start_x + 3, 18))
    screen.blit(t_main, (start_x, 15))
    
    screen.blit(s_surf, (start_x + t_main.get_width() + gap, 32))

def draw_hotel():
    rect = pygame.Rect(HOTEL_X, HOTEL_Y, HOTEL_W, HOTEL_H)
    pygame.draw.rect(screen, C_WALL, rect)
    pygame.draw.rect(screen, (60, 60, 70), rect, 4)

    # Elevator shaft background
    elev_x = HOTEL_X + ELEVATOR_COL * CELL_W
    shaft_rect = pygame.Rect(elev_x, HOTEL_Y, CELL_W, HOTEL_H)
    pygame.draw.rect(screen, C_ELEVATOR_BG, shaft_rect)

    # cables
    cable_x1 = elev_x + CELL_W // 3
    cable_x2 = elev_x + 2 * CELL_W // 3
    pygame.draw.line(screen, C_CABLES, (cable_x1, HOTEL_Y), (cable_x1, HOTEL_Y + HOTEL_H), 3)
    pygame.draw.line(screen, C_CABLES, (cable_x2, HOTEL_Y), (cable_x2, HOTEL_Y + HOTEL_H), 3)

    # floors + elevator doors
    for f in range(FLOORS):
        y = HOTEL_Y + f * FLOOR_H

        # floor divider
        if f > 0:
            pygame.draw.line(screen, (200, 190, 180), (HOTEL_X, y), (HOTEL_X + HOTEL_W, y), 6)

        # elevator glass doors per floor
        door_margin = max(10, CELL_W // 10)
        d_rect = pygame.Rect(elev_x + door_margin, y + 10, CELL_W - 2*door_margin, FLOOR_H - 16)

        pygame.draw.rect(screen, (190, 200, 210), d_rect, width=4, border_radius=4)

        pane_w = (d_rect.w - 12) // 2
        pygame.draw.rect(screen, C_GLASS, (d_rect.x + 4, d_rect.y + 4, pane_w, d_rect.h - 8))
        pygame.draw.rect(screen, C_GLASS, (d_rect.x + pane_w + 8, d_rect.y + 4, pane_w, d_rect.h - 8))

        # reflections
        pygame.draw.line(screen, WHITE, (d_rect.x + 8, d_rect.y + 10), (d_rect.x + 20, d_rect.y + 25), 2)
        pygame.draw.line(screen, WHITE, (d_rect.x + pane_w + 12, d_rect.y + 10), (d_rect.x + pane_w + 24, d_rect.y + 25), 2)

    # doors (rooms)
    door_w = max(50, int(CELL_W * 0.62))
    door_h = max(70, int(FLOOR_H * 0.62))

    for f in range(FLOORS):
        for r in range(ROOMS_PER_FLOOR):
            if r == ELEVATOR_COL:
                continue
            cx = HOTEL_X + r * CELL_W + CELL_W // 2
            cy = HOTEL_Y + f * FLOOR_H + FLOOR_H // 2 + 10

            d_rect = pygame.Rect(cx - door_w//2, cy - door_h//2 + 15, door_w, door_h)
            pygame.draw.rect(screen, C_DOOR_TRIM, (d_rect.x - 4, d_rect.y - 4, d_rect.w + 8, d_rect.h + 8))
            pygame.draw.rect(screen, C_DOOR, d_rect)

            # door window
            win = pygame.Rect(d_rect.x + d_rect.w//5, d_rect.y + 12, d_rect.w - 2*(d_rect.w//5), 20)
            pygame.draw.rect(screen, C_GLASS, win)

            # knob
            pygame.draw.circle(screen, GOLD, (d_rect.right - 10, d_rect.centery + 5), 4)

def draw_character(x, y):
    pygame.draw.rect(screen, (220, 20, 60), (x - 14, y - 34, 28, 34), border_radius=5)
    pygame.draw.circle(screen, (255, 224, 189), (x, y - 42), 14)
    pygame.draw.arc(screen, GOLD, (x - 14, y - 56, 28, 28), 0, math.pi, 10)
    pygame.draw.rect(screen, BLACK, (x - 10, y, 8, 16))
    pygame.draw.rect(screen, BLACK, (x + 2, y, 8, 16))
    pygame.draw.circle(screen, GOLD, (x, y - 28), 3)
    pygame.draw.circle(screen, GOLD, (x, y - 18), 3)

def door_center_for_goal(goal_pos: int):
    gf, gr = pos_from_state(goal_pos)
    cx = HOTEL_X + gr * CELL_W + CELL_W // 2
    cy = HOTEL_Y + gf * FLOOR_H + FLOOR_H // 2 + 10
    return cx, cy

def draw_request(goal_pos: int, served: bool, blink: bool):
    gf, gr = pos_from_state(goal_pos)
    if gr == ELEVATOR_COL:
        return

    cx, _cy = door_center_for_goal(goal_pos)
    bx = cx + CELL_W // 2 - 22
    by = HOTEL_Y + gf * FLOOR_H + 18

    if served:
        pygame.draw.circle(screen, GREEN, (bx + 16, by + 16), 16)
        pygame.draw.line(screen, WHITE, (bx+7, by+16), (bx+14, by+22), 3)
        pygame.draw.line(screen, WHITE, (bx+14, by+22), (bx+25, by+8), 3)
    else:
        if blink:
            pygame.draw.rect(screen, WHITE, (bx, by, 50, 36), border_radius=8)
            pygame.draw.circle(screen, RED, (bx + 25, by + 18), 8)

def pos_to_target_xy(pos_state: int):
    f, r = pos_from_state(pos_state)
    x = HOTEL_X + r * CELL_W + CELL_W // 2
    y = HOTEL_Y + f * FLOOR_H + FLOOR_H - 15
    return x, y

# =========================================================
# UI / BUTTONS
# =========================================================
def draw_ui_panel_bg():
    pygame.draw.rect(screen, C_UI_BG, (PANEL_X, 0, WIDTH - PANEL_X, HEIGHT))
    pygame.draw.line(screen, (200, 200, 210), (PANEL_X, 0), (PANEL_X, HEIGHT), 3)

def button(rect, color, txt, sub=None, small=False, hover_color=None):
    mx, my = pygame.mouse.get_pos()
    is_hover = rect.collidepoint(mx, my)

    # Use hover color if hovering
    draw_color = hover_color if (is_hover and hover_color) else color

    pygame.draw.rect(screen, draw_color, rect, border_radius=8)

    # font selection
    tfont = FONT_UI_SMALL if small else FONT_UI
    sfont = FONT_UI_TINY if small else FONT_TABLE

    ts = tfont.render(txt, True, WHITE)

    if sub:
        # If there is a subtitle, use fixed spacing (top-heavy)
        screen.blit(ts, (rect.x + 15, rect.y + 12))
        
        ss = sfont.render(sub, True, (220, 220, 220))
        screen.blit(ss, (rect.x + 15, rect.y + 36))
    else:
        # If SINGLE line, center it vertically
        text_h = ts.get_height()
        center_y = rect.centery - (text_h // 2)
        screen.blit(ts, (rect.x + 15, center_y))


def draw_table(Q, goal_pos: int, server_pos: int):
    list_x = PANEL_X + 25
    list_w = 330
    TABLE_TOP_PADDING = 18
    list_y = 350 + TABLE_GAP
    bottom_padding = 40
    list_h = max(200, HEIGHT - list_y - bottom_padding)
    pygame.draw.rect(screen, (210, 215, 225), (list_x, list_y, list_w, list_h), border_radius=6)

    # Header
    screen.blit(FONT_TABLE.render("State", True, (80,80,90)), (list_x+10, list_y+10))
    screen.blit(FONT_TABLE.render("Action", True, (80,80,90)), (list_x+85, list_y+10))
    screen.blit(FONT_TABLE.render("Max Q", True, (80,80,90)), (list_x+225, list_y+10))

    row_h = 20
    rows_to_show = (list_h - 40) // row_h

    start_idx = max(0, min(server_pos - rows_to_show//2, NUM_POS - rows_to_show))

    for i in range(rows_to_show):
        pos_idx = start_idx + i
        if pos_idx >= NUM_POS:
            break

        y = list_y + 35 + i * row_h

        if pos_idx == server_pos:
            pygame.draw.rect(screen, (255, 245, 200), (list_x+1, y, list_w-2, row_h))
        elif pos_idx == goal_pos:
            pygame.draw.rect(screen, (230, 255, 230), (list_x+1, y, list_w-2, row_h))

        s_idx = encode(pos_idx, goal_pos)
        acts = valid_actions_pos(pos_idx)

        if acts:
            ba = greedy_action(Q, pos_idx, goal_pos)
            qv = Q[s_idx][ba]
            act_str = ACTIONS[ba]
        else:
            qv = 0.0
            act_str = "—"

        txt_col = BLACK if qv != 0 else (150, 150, 150)

        screen.blit(FONT_TABLE.render(f"{pos_idx:02d}", True, txt_col), (list_x+10, y+2))
        screen.blit(FONT_TABLE.render(act_str, True, txt_col), (list_x+85, y+2))
        screen.blit(FONT_TABLE.render(f"{qv:6.2f}", True, txt_col), (list_x+225, y+2))


# =========================================================
# SCENES
# =========================================================
class Scene:
    MENU = "menu"
    TRAIN = "train"
    GAME = "game"

@dataclass
class ButtonSet:
    a: pygame.Rect
    b: pygame.Rect
    c: pygame.Rect
    d: pygame.Rect | None = None

def make_rect(x, y, w, h):
    return pygame.Rect(x, y, w, h)

def menu_buttons():
    return ButtonSet(
        a=make_rect(PANEL_X+25, 110, 330, 65),   # TRAIN
        b=make_rect(PANEL_X+25, 190, 330, 65),   # GAME
        c=make_rect(PANEL_X+25, 270, 330, 65),   # EXIT
    )

def train_buttons():
    return ButtonSet(
        a=make_rect(PANEL_X+25, 60, 330, 65),     # TRAIN
        b=make_rect(PANEL_X+25, 135, 330, 65),    # NEW REQUEST
        c=make_rect(PANEL_X+25, 210, 330, 65),    # AUTO-SERVE demo toggle
        d=make_rect(PANEL_X+25, 285, 330, 65),    # BACK TO MENU
    )

def game_buttons():
    return ButtonSet(
        a=make_rect(PANEL_X+25, 60, 330, 65),     # NEW REQUEST
        b=make_rect(PANEL_X+25, 135, 330, 65),    # BACK TO MENU
        c=make_rect(PANEL_X+25, 210, 330, 65),    # EXIT
    )

# =========================================================
# MAIN APP STATE
# =========================================================
R_UNIVERSAL = build_R_universal()

Q = init_Q()
episodes_trained = 0

loaded_ok = False
load_info = load_Q()
if isinstance(load_info, dict):
    Q = load_info["Q"]
    episodes_trained = int(load_info.get("episodes_trained", 0))
    loaded_ok = True
elif isinstance(load_info, tuple) and load_info[0] == "incompatible":
    loaded_ok = False

# Demo states
server_pos = random.randint(0, NUM_POS-1)
goal_pos = random.choice(ROOM_POSITIONS)
while goal_pos == server_pos:
    goal_pos = random.choice(ROOM_POSITIONS)

served = False
auto_demo = False

# animation position
curr_x, curr_y = pos_to_target_xy(server_pos)
blink_timer = 0

scene = Scene.MENU
message = "Welcome! Train first, then play GAME using the saved AI."

# training in batches (keeps UI responsive)
training_remaining = 0
TRAIN_BATCH = 250

# AI movement timing
move_timer = 0.0
MOVE_INTERVAL = 0.12  # seconds per step

def new_request(randomize_server=True):
    global server_pos, goal_pos, served, curr_x, curr_y
    if randomize_server:
        server_pos = random.randint(0, NUM_POS-1)
    goal = random.choice(ROOM_POSITIONS)
    while goal == server_pos:
        goal = random.choice(ROOM_POSITIONS)
    goal_pos = goal
    served = False
    curr_x, curr_y = pos_to_target_xy(server_pos)

def handle_ai_step(dt):
    global server_pos, served, move_timer
    if served:
        return
    move_timer += dt
    if move_timer < MOVE_INTERVAL:
        return
    move_timer = 0.0

    a = greedy_action(Q, server_pos, goal_pos)
    server_pos = step_pos(server_pos, a)
    if server_pos == goal_pos:
        served = True

# =========================================================
# MAIN LOOP
# =========================================================
running = True
while running:
    dt = clock.tick(FPS) / 1000.0
    blink_timer += 1
    blink_on = (blink_timer // 30) % 2 == 0

    click_pos = None
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            click_pos = event.pos

    # ---------------------------
    # TRAINING (non-blocking)
    # ---------------------------
    if training_remaining > 0:
        batch = min(TRAIN_BATCH, training_remaining)
        train_batch(Q, R_UNIVERSAL, episodes=batch, epsilon=EPSILON)
        episodes_trained += batch
        training_remaining -= batch
        if training_remaining == 0:
            save_Q(Q, episodes_trained)
            message = f"Training done & saved! Episodes: {episodes_trained}. You can play GAME."

    # ---------------------------
    # AUTO DEMO (train scene only)
    # ---------------------------
    if scene == Scene.TRAIN and auto_demo and episodes_trained > 0:
        handle_ai_step(dt)

    # ---------------------------
    # GAME scene always AI
    # ---------------------------
    if scene == Scene.GAME:
        if episodes_trained > 0:
            handle_ai_step(dt)
        else:
            served = False

    # smooth character motion
    target_x, target_y = pos_to_target_xy(server_pos)
    curr_x += (target_x - curr_x) * 0.30
    curr_y += (target_y - curr_y) * 0.30

    # ---------------------------
    # DRAW
    # ---------------------------
    draw_background()
    draw_titles()
    draw_hotel()
    draw_request(goal_pos, served, blink_on)
    draw_character(int(curr_x), int(curr_y))

    draw_ui_panel_bg()

    if scene == Scene.MENU:
            btns = menu_buttons()
            button(btns.a, C_BTN_TRAIN, "TRAIN", hover_color=C_BTN_TRAIN_H)
            button(btns.b, C_BTN_NEW, "PLAY", hover_color=C_BTN_NEW_H)
            button(btns.c, C_BTN_EXIT, "EXIT", hover_color=C_BTN_EXIT_H)

            status_y = 360
            if os.path.exists(SAVE_PATH) and loaded_ok:
                st = f"Saved model found: episodes={episodes_trained}"
                col = (0, 110, 0) # Green
            elif os.path.exists(SAVE_PATH) and not loaded_ok:
                st = "Saved model found but CONFIG changed (re-train)."
                col = (200, 80, 0) # Orange (Adjusted slightly for readability)
            else:
                st = "No saved model yet. Go TRAIN first."
                col = (200, 80, 0) # Orange

            # ✅ FIXED: Wrap the "Orange" status text so it doesn't get cut off
            st_lines = wrap_text(st, FONT_MSG, 330)
            for line in st_lines:
                screen.blit(FONT_MSG.render(line, True, col), (PANEL_X+25, status_y))
                status_y += 22  # Move down for the next line

            # Add a small gap before the next message
            status_y += 15

            menu_msg = "Choose TRAIN to improve the AI or GAME to watch it serve requests."
            msg_lines = wrap_text(menu_msg, FONT_TABLE, 330)

            for i, line in enumerate(msg_lines):  
                screen.blit(FONT_TABLE.render(line, True, (40,40,50)), (PANEL_X+25, status_y + i*18))

            if click_pos:
                if btns.a.collidepoint(click_pos):
                    scene = Scene.TRAIN
                    auto_demo = False
                    message = "TRAIN mode: Click TRAIN to learn (universal). Saved automatically."
                elif btns.b.collidepoint(click_pos):
                    if episodes_trained <= 0:
                        message = "⚠ Train first (no saved Q-table)."
                    else:
                        scene = Scene.GAME
                        auto_demo = False
                        new_request(randomize_server=True)
                        message = "GAME mode: AI is serving requests using the trained Q-table."
                elif btns.c.collidepoint(click_pos):
                    running = False

    elif scene == Scene.TRAIN:
        btns = train_buttons()

        if training_remaining > 0:
            sub = f"Training... remaining: {training_remaining}"
        else:
            sub = f"Episodes trained: {episodes_trained}"

        # 1. FIXED: Added hover_color=C_BTN_TRAIN_H
        button(btns.a, C_BTN_TRAIN, f"TRAIN +{TRAIN_EPISODES_PER_CLICK} episodes", sub, small=True, hover_color=C_BTN_TRAIN_H)

        # 2. FIXED: Added hover_color=C_BTN_NEW_H
        button(btns.b, C_BTN_NEW, "NEW REQUEST (random)", small=True, hover_color=C_BTN_NEW_H)

        # 3. FIXED: Logic to swap Orange (OFF) and Green (ON) with hovers
        if auto_demo:
            btn_c_color = C_BTN_GREEN
            btn_c_hover = C_BTN_GREEN_H
            status_text = "Status: ON"
        else:
            btn_c_color = C_BTN_ORANGE
            btn_c_hover = C_BTN_ORANGE_H
            status_text = "Status: OFF"
        
        button(btns.c, btn_c_color, "AUTO-SERVE demo (toggle)", status_text, small=True, hover_color=btn_c_hover)

        # (Button D was already working, kept as is)
        button(btns.d, C_BTN_BACK, "BACK TO MENU", small=True, hover_color=C_BTN_BACK_H)

        if episodes_trained > 0:
            draw_table(Q, goal_pos, server_pos)
        else:
            screen.blit(FONT_TABLE.render("Q-table is empty. Train to see learned actions.", True, (90,90,90)),
                        (PANEL_X+25, 380))

        if click_pos:
            if btns.a.collidepoint(click_pos):
                if training_remaining == 0:
                    training_remaining = TRAIN_EPISODES_PER_CLICK
                    message = "Training started..."
            elif btns.b.collidepoint(click_pos):
                new_request(randomize_server=True)
                served = False
                message = "New request created. Toggle AUTO-SERVE demo to watch AI."
            elif btns.c.collidepoint(click_pos):
                if episodes_trained <= 0:
                    message = "⚠ Train first."
                else:
                    auto_demo = not auto_demo
                    message = "Demo ON." if auto_demo else "Demo OFF."
            elif btns.d and btns.d.collidepoint(click_pos):
                scene = Scene.MENU
                auto_demo = False
                message = "Back to menu."

    elif scene == Scene.GAME:
        btns = game_buttons()

        button(btns.a, C_BTN_NEW, "NEW REQUEST (random)")
        button(btns.b, C_BTN_BACK, "BACK TO MENU", hover_color=C_BTN_BACK_H)
        button(btns.c, C_BTN_EXIT, "EXIT", hover_color=C_BTN_EXIT_H)

        draw_table(Q, goal_pos, server_pos)

        # auto next request after serve
        if served:
            if move_timer == 0.0:
                move_timer = -0.8  # delay start
            else:
                move_timer += dt
                if move_timer >= 0.0:
                    move_timer = 0.0
                    new_request(randomize_server=True)
                    served = False

        if click_pos:
            if btns.a.collidepoint(click_pos):
                new_request(randomize_server=True)
                served = False
                move_timer = 0.0
            elif btns.b.collidepoint(click_pos):
                scene = Scene.MENU
                auto_demo = False
                message = "Back to menu."
            elif btns.c.collidepoint(click_pos):
                running = False

    pygame.display.flip()

pygame.quit()
