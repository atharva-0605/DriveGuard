export type SnakeMoveDir = 'UP' | 'DOWN' | 'LEFT' | 'RIGHT'
export type SnakeHeadSignal = SnakeMoveDir | 'NEUTRAL' | 'UNAVAILABLE'
export type SnakeBoardStatus = 'idle' | 'playing' | 'paused' | 'game_over' | 'completed'

export interface GridPoint {
  x: number
  y: number
}

export interface SnakeGameState {
  gridSize: number
  targetScore: number
  snake: GridPoint[]
  apple: GridPoint | null
  direction: SnakeMoveDir
  pendingDirection: SnakeMoveDir
  score: number
  status: SnakeBoardStatus
  stepsTaken: number
}

export const DEFAULT_SNAKE_GRID_SIZE = 16
export const DEFAULT_SNAKE_TARGET_SCORE = 10

const DIR_DELTAS: Record<SnakeMoveDir, GridPoint> = {
  UP: { x: 0, y: -1 },
  DOWN: { x: 0, y: 1 },
  LEFT: { x: -1, y: 0 },
  RIGHT: { x: 1, y: 0 },
}

export function isOppositeDirection(a: SnakeMoveDir, b: SnakeMoveDir): boolean {
  return (
    (a === 'UP' && b === 'DOWN') ||
    (a === 'DOWN' && b === 'UP') ||
    (a === 'LEFT' && b === 'RIGHT') ||
    (a === 'RIGHT' && b === 'LEFT')
  )
}

export function spawnApple(
  snake: GridPoint[],
  gridSize: number,
  rng: () => number = Math.random,
): GridPoint | null {
  const occupied = new Set(snake.map((p) => `${p.x},${p.y}`))
  const free: GridPoint[] = []
  for (let y = 0; y < gridSize; y += 1) {
    for (let x = 0; x < gridSize; x += 1) {
      if (!occupied.has(`${x},${y}`)) {
        free.push({ x, y })
      }
    }
  }
  if (free.length === 0) return null
  const idx = Math.min(free.length - 1, Math.max(0, Math.floor(rng() * free.length)))
  return free[idx]
}

export function createInitialSnakeState(
  gridSize = DEFAULT_SNAKE_GRID_SIZE,
  targetScore = DEFAULT_SNAKE_TARGET_SCORE,
  rng: () => number = Math.random,
): SnakeGameState {
  const midY = Math.floor(gridSize / 2)
  const midX = Math.floor(gridSize / 2)
  const snake: GridPoint[] = [
    { x: midX, y: midY },
    { x: (midX - 1 + gridSize) % gridSize, y: midY },
    { x: (midX - 2 + gridSize) % gridSize, y: midY },
  ]
  return {
    gridSize,
    targetScore,
    snake,
    apple: spawnApple(snake, gridSize, rng),
    direction: 'RIGHT',
    pendingDirection: 'RIGHT',
    score: 0,
    status: 'idle',
    stepsTaken: 0,
  }
}

export function applyHeadDirection(
  state: SnakeGameState,
  signal: SnakeHeadSignal,
): SnakeGameState {
  if (state.status !== 'playing') return state
  if (signal === 'NEUTRAL' || signal === 'UNAVAILABLE') return state
  if (isOppositeDirection(state.direction, signal)) return state
  if (state.pendingDirection === signal) return state
  return {
    ...state,
    pendingDirection: signal,
  }
}

export function stepSnakeState(
  state: SnakeGameState,
  rng: () => number = Math.random,
): SnakeGameState {
  if (state.status !== 'playing') return state

  const moveDir = isOppositeDirection(state.direction, state.pendingDirection)
    ? state.direction
    : state.pendingDirection

  const delta = DIR_DELTAS[moveDir]
  const head = state.snake[0]
  const nextHead: GridPoint = {
    x: (head.x + delta.x + state.gridSize) % state.gridSize,
    y: (head.y + delta.y + state.gridSize) % state.gridSize,
  }

  const ateApple =
    state.apple !== null && nextHead.x === state.apple.x && nextHead.y === state.apple.y

  // If not eating, tail moves out of its cell on this tick, so ignore final segment for collision.
  const bodyToCheck = ateApple ? state.snake : state.snake.slice(0, -1)
  const collided = bodyToCheck.some((seg) => seg.x === nextHead.x && seg.y === nextHead.y)
  if (collided) {
    return {
      ...state,
      direction: moveDir,
      status: 'game_over',
      stepsTaken: state.stepsTaken + 1,
    }
  }

  const nextSnake = ateApple
    ? [nextHead, ...state.snake]
    : [nextHead, ...state.snake.slice(0, -1)]
  const nextScore = ateApple ? state.score + 1 : state.score

  if (ateApple && nextScore >= state.targetScore) {
    return {
      ...state,
      snake: nextSnake,
      apple: null,
      direction: moveDir,
      pendingDirection: moveDir,
      score: nextScore,
      status: 'completed',
      stepsTaken: state.stepsTaken + 1,
    }
  }

  const nextApple = ateApple ? spawnApple(nextSnake, state.gridSize, rng) : state.apple
  return {
    ...state,
    snake: nextSnake,
    apple: nextApple,
    direction: moveDir,
    pendingDirection: moveDir,
    score: nextScore,
    stepsTaken: state.stepsTaken + 1,
  }
}
