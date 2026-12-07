import { useState, useMemo, useEffect, useRef, useCallback } from 'react'
import { Canvas, useThree } from '@react-three/fiber'
import { OrbitControls, Text, Line } from '@react-three/drei'
import * as THREE from 'three'
import './App.css'

// ── Palettes (P & Q deliberately different from axis colors R/G/B) ──
const PALETTES = [
  { name: 'Classic', P: '#ec4899', Q: '#14b8a6', projXY: '#f59e0b', projXZ: '#10b981', projYZ: '#a855f7', angle: '#e879f9', intersection: '#22d3ee', axisX: '#ef4444', axisY: '#22c55e', axisZ: '#3b82f6' },
  { name: 'Ocean',   P: '#f472b6', Q: '#06b6d4', projXY: '#fbbf24', projXZ: '#2dd4bf', projYZ: '#818cf8', angle: '#c084fc', intersection: '#38bdf8', axisX: '#f87171', axisY: '#4ade80', axisZ: '#60a5fa' },
  { name: 'Sunset',  P: '#f97316', Q: '#a855f7', projXY: '#facc15', projXZ: '#34d399', projYZ: '#fb7185', angle: '#e879f9', intersection: '#38bdf8', axisX: '#dc2626', axisY: '#65a30d', axisZ: '#4f46e5' },
  { name: 'Forest',  P: '#d97706', Q: '#0d9488', projXY: '#84cc16', projXZ: '#06b6d4', projYZ: '#a78bfa', angle: '#f472b6', intersection: '#818cf8', axisX: '#b91c1c', axisY: '#16a34a', axisZ: '#1d4ed8' },
  { name: 'Neon',    P: '#eab308', Q: '#d946ef', projXY: '#fb923c', projXZ: '#22d3ee', projYZ: '#4ade80', angle: '#f43f5e', intersection: '#a3e635', axisX: '#ff6b6b', axisY: '#22c55e', axisZ: '#818cf8' },
]

function getColors(idx) {
  const p = PALETTES[idx]
  return { ...p, planeP: p.P, planeQ: p.Q }
}

// ── Point presets ──
const PRESETS = [
  { label: 'Example 1', p: [1, 3, 1], q: [3, 1, 3], desc: 'Large angle (~52°) — very different projections' },
  { label: 'Example 2', p: [2, 2, 2], q: [2.5, 2.5, 1], desc: 'Small angle (~8°) — nearby points, similar projections' },
  { label: 'Example 3', p: [0.5, 3, 2], q: [3, 0.5, 0.5], desc: 'Near-perpendicular planes (~73°)' },
]

// ── Helpers ──
function v3(arr) { return new THREE.Vector3(arr[0], arr[1], arr[2]) }

function getProjections(pt) {
  return {
    xy: new THREE.Vector3(pt[0], pt[1], 0),
    xz: new THREE.Vector3(pt[0], 0, pt[2]),
    yz: new THREE.Vector3(0, pt[1], pt[2]),
  }
}

function computePlaneNormal(pxy, pxz, pyz) {
  const v1 = new THREE.Vector3().subVectors(pxz, pxy)
  const v2 = new THREE.Vector3().subVectors(pyz, pxy)
  const n = new THREE.Vector3().crossVectors(v1, v2)
  return n.length() > 0.0001 ? n.normalize() : new THREE.Vector3(0, 1, 0)
}

function computeAngle(n1, n2) {
  return Math.acos(THREE.MathUtils.clamp(n1.dot(n2), -1, 1))
}

function computeIntersectionLine(n1, pt1, n2, pt2) {
  const direction = new THREE.Vector3().crossVectors(n1, n2)
  if (direction.length() < 0.001) return null
  direction.normalize()
  const d1 = n1.dot(pt1)
  const d2 = n2.dot(pt2)
  const pairs = [
    { a: n1.x, b: n1.y, c: n2.x, d: n2.y, mk: (x, y) => new THREE.Vector3(x, y, 0) },
    { a: n1.x, b: n1.z, c: n2.x, d: n2.z, mk: (x, z) => new THREE.Vector3(x, 0, z) },
    { a: n1.y, b: n1.z, c: n2.y, d: n2.z, mk: (y, z) => new THREE.Vector3(0, y, z) },
  ]
  for (const { a, b, c, d: dd, mk } of pairs) {
    const det = a * dd - b * c
    if (Math.abs(det) > 0.001) {
      const u = (d1 * dd - d2 * b) / det
      const v = (a * d2 - c * d1) / det
      return { point: mk(u, v), direction }
    }
  }
  return null
}

function fmtCoord(arr) {
  return `(${arr.map(v => v.toFixed(1)).join(', ')})`
}

// ── Draggable Point ──
function DraggablePoint({ position, color, name, axisColors, onDrag, onDragStart, onDragEnd, size = 0.1 }) {
  const meshRef = useRef()
  const { camera, raycaster, gl } = useThree()
  const dragPlane = useRef(new THREE.Plane())
  const offset = useRef(new THREE.Vector3())
  const isDragging = useRef(false)
  const intersection = useRef(new THREE.Vector3())

  const handlePointerDown = useCallback((e) => {
    e.stopPropagation()
    isDragging.current = true
    onDragStart?.()
    const camDir = new THREE.Vector3()
    camera.getWorldDirection(camDir)
    const pos = v3(position)
    dragPlane.current.setFromNormalAndCoplanarPoint(camDir, pos)
    raycaster.setFromCamera(
      { x: (e.clientX / gl.domElement.clientWidth) * 2 - 1, y: -(e.clientY / gl.domElement.clientHeight) * 2 + 1 },
      camera
    )
    raycaster.ray.intersectPlane(dragPlane.current, intersection.current)
    offset.current.subVectors(pos, intersection.current)
    gl.domElement.style.cursor = 'grabbing'
  }, [position, camera, raycaster, gl, onDragStart])

  useEffect(() => {
    const dom = gl.domElement
    const handleMove = (e) => {
      if (!isDragging.current) return
      raycaster.setFromCamera(
        { x: (e.clientX / dom.clientWidth) * 2 - 1, y: -(e.clientY / dom.clientHeight) * 2 + 1 },
        camera
      )
      raycaster.ray.intersectPlane(dragPlane.current, intersection.current)
      const newPos = intersection.current.clone().add(offset.current)
      newPos.x = THREE.MathUtils.clamp(newPos.x, 0.1, 3.4)
      newPos.y = THREE.MathUtils.clamp(newPos.y, 0.1, 3.4)
      newPos.z = THREE.MathUtils.clamp(newPos.z, 0.1, 3.4)
      onDrag?.([newPos.x, newPos.y, newPos.z])
    }
    const handleUp = () => {
      if (isDragging.current) {
        isDragging.current = false
        onDragEnd?.()
        dom.style.cursor = 'auto'
      }
    }
    dom.addEventListener('pointermove', handleMove)
    dom.addEventListener('pointerup', handleUp)
    return () => {
      dom.removeEventListener('pointermove', handleMove)
      dom.removeEventListener('pointerup', handleUp)
    }
  }, [camera, raycaster, gl, onDrag, onDragEnd])

  return (
    <group position={position}>
      <mesh ref={meshRef} onPointerDown={handlePointerDown}
        onPointerOver={() => { if (!isDragging.current) gl.domElement.style.cursor = 'grab' }}
        onPointerOut={() => { if (!isDragging.current) gl.domElement.style.cursor = 'auto' }}>
        <sphereGeometry args={[size, 32, 32]} />
        <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.3} />
      </mesh>
      <Text position={[-0.35, size + 0.18, 0]} fontSize={0.17} color={color} fontWeight="bold" anchorX="center" anchorY="bottom">
        {name} (
      </Text>
      <Text position={[-0.08, size + 0.18, 0]} fontSize={0.17} color={axisColors.x} fontWeight="bold" anchorX="center" anchorY="bottom">
        {position[0].toFixed(1)}
      </Text>
      <Text position={[0.07, size + 0.18, 0]} fontSize={0.17} color={color} anchorX="center" anchorY="bottom">,</Text>
      <Text position={[0.2, size + 0.18, 0]} fontSize={0.17} color={axisColors.y} fontWeight="bold" anchorX="center" anchorY="bottom">
        {position[1].toFixed(1)}
      </Text>
      <Text position={[0.35, size + 0.18, 0]} fontSize={0.17} color={color} anchorX="center" anchorY="bottom">,</Text>
      <Text position={[0.48, size + 0.18, 0]} fontSize={0.17} color={axisColors.z} fontWeight="bold" anchorX="center" anchorY="bottom">
        {position[2].toFixed(1)}
      </Text>
      <Text position={[0.6, size + 0.18, 0]} fontSize={0.17} color={color} anchorX="center" anchorY="bottom">)</Text>
    </group>
  )
}

// ── Static 3D components ──
function ProjectionPoint({ position, color, label, size = 0.05 }) {
  return (
    <group position={position}>
      <mesh>
        <sphereGeometry args={[size, 16, 16]} />
        <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.2} />
      </mesh>
      {label && (
        <Text position={[0, size + 0.12, 0]} fontSize={0.12} color={color} anchorX="center" anchorY="bottom">
          {label}
        </Text>
      )}
    </group>
  )
}

function DashedConnection({ start, end, color }) {
  return <Line points={[start.toArray(), end.toArray()]} color={color} lineWidth={1} dashed dashSize={0.08} gapSize={0.06} opacity={0.5} transparent />
}

function SolidLine({ start, end, color, lineWidth = 2, opacity = 1 }) {
  return <Line points={[start.toArray(), end.toArray()]} color={color} lineWidth={lineWidth} opacity={opacity} transparent={opacity < 1} />
}

function TriangleFill({ p1, p2, p3, color, opacity = 0.3 }) {
  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([p1.x,p1.y,p1.z, p2.x,p2.y,p2.z, p3.x,p3.y,p3.z]), 3))
    geo.computeVertexNormals()
    return geo
  }, [p1, p2, p3])
  return <mesh geometry={geometry}><meshStandardMaterial color={color} transparent opacity={opacity} side={THREE.DoubleSide} depthWrite={false} /></mesh>
}

function PlaneQuad({ p1, p2, p3, color, opacity = 0.2, size = 5.0 }) {
  const { center, quaternion } = useMemo(() => {
    const normal = computePlaneNormal(p1, p2, p3)
    const c = new THREE.Vector3().addVectors(p1, p2).add(p3).divideScalar(3)
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), normal)
    return { center: c, quaternion: q }
  }, [p1, p2, p3])
  return <mesh position={center} quaternion={quaternion}><planeGeometry args={[size, size]} /><meshStandardMaterial color={color} transparent opacity={opacity} side={THREE.DoubleSide} depthWrite={false} /></mesh>
}

function CoordPlane({ axis, colors, size = 3.5, opacity = 0.06 }) {
  const { position, rotation, color } = useMemo(() => {
    switch (axis) {
      case 'xy': return { position: [size/2, size/2, 0], rotation: [0,0,0], color: colors.projXY }
      case 'xz': return { position: [size/2, 0, size/2], rotation: [Math.PI/2,0,0], color: colors.projXZ }
      case 'yz': return { position: [0, size/2, size/2], rotation: [0,Math.PI/2,0], color: colors.projYZ }
      default: return { position: [0,0,0], rotation: [0,0,0], color: '#fff' }
    }
  }, [axis, size, colors])
  return <mesh position={position} rotation={rotation}><planeGeometry args={[size, size]} /><meshStandardMaterial color={color} transparent opacity={opacity} side={THREE.DoubleSide} depthWrite={false} /></mesh>
}

function GridLines({ size = 3.5, divisions = 7, theme }) {
  const gridColor = theme === 'dark' ? '#5a6578' : '#999faa'
  const lines = useMemo(() => {
    const result = []
    const step = size / divisions
    for (let i = 0; i <= divisions; i++) {
      const v = i * step
      result.push([v,0,0],[v,size,0], [0,v,0],[size,v,0])
      result.push([v,0,0],[v,0,size], [0,0,v],[size,0,v])
      result.push([0,v,0],[0,v,size], [0,0,v],[0,size,v])
    }
    return result
  }, [size, divisions])
  return <>
    {Array.from({ length: lines.length / 2 }).map((_, i) => (
      <Line key={i} points={[lines[i*2], lines[i*2+1]]} color={gridColor} lineWidth={0.5} opacity={0.4} transparent />
    ))}
  </>
}

function Axes({ size = 3.5, colors }) {
  return <>
    <Line points={[[0,0,0],[size,0,0]]} color={colors.axisX} lineWidth={2.5} opacity={0.7} transparent />
    <Text position={[size+0.15,0,0]} fontSize={0.18} color={colors.axisX}>X</Text>
    <Line points={[[0,0,0],[0,size,0]]} color={colors.axisY} lineWidth={2.5} opacity={0.7} transparent />
    <Text position={[0,size+0.15,0]} fontSize={0.18} color={colors.axisY}>Y</Text>
    <Line points={[[0,0,0],[0,0,size]]} color={colors.axisZ} lineWidth={2.5} opacity={0.7} transparent />
    <Text position={[0,0,size+0.15]} fontSize={0.18} color={colors.axisZ}>Z</Text>
  </>
}

function IntersectionLineViz({ n1, pt1, n2, pt2, color, length = 7 }) {
  const { start, end } = useMemo(() => {
    const r = computeIntersectionLine(n1, pt1, n2, pt2)
    if (!r) return { start: new THREE.Vector3(), end: new THREE.Vector3() }
    const half = r.direction.clone().multiplyScalar(length / 2)
    return { start: r.point.clone().sub(half), end: r.point.clone().add(half) }
  }, [n1, pt1, n2, pt2, length])
  return <SolidLine start={start} end={end} color={color} lineWidth={3} opacity={0.9} />
}

function DihedralAngle({ n1, pt1, n2, pt2, color, colors, wingLength = 1.2, arcRadius = 0.8 }) {
  const { wingEndP, wingEndQ, arcPoints, anchorPoint } = useMemo(() => {
    const r = computeIntersectionLine(n1, pt1, n2, pt2)
    if (!r) return { wingEndP: null, wingEndQ: null, arcPoints: [], anchorPoint: null }
    const { point: linePoint, direction: lineDir } = r
    const anchor = linePoint.clone()
    const wingP = new THREE.Vector3().crossVectors(lineDir, n1).normalize()
    const wingQ = new THREE.Vector3().crossVectors(lineDir, n2).normalize()
    if (wingP.dot(wingQ) > 0.95) wingQ.negate()
    const wEndP = anchor.clone().add(wingP.clone().multiplyScalar(wingLength))
    const wEndQ = anchor.clone().add(wingQ.clone().multiplyScalar(wingLength))
    const angle = Math.acos(THREE.MathUtils.clamp(wingP.dot(wingQ), -1, 1))
    const arcAxis = new THREE.Vector3().crossVectors(wingP, wingQ)
    if (arcAxis.length() < 0.001) return { wingEndP: null, wingEndQ: null, arcPoints: [], anchorPoint: null }
    arcAxis.normalize()
    const pts = []
    for (let i = 0; i <= 40; i++) {
      const t = (i / 40) * angle
      const v = wingP.clone()
      const k = arcAxis
      const dot = k.dot(v)
      const cross = new THREE.Vector3().crossVectors(k, v)
      const rotated = v.multiplyScalar(Math.cos(t)).add(cross.multiplyScalar(Math.sin(t))).add(k.clone().multiplyScalar(dot * (1 - Math.cos(t))))
      pts.push(anchor.clone().add(rotated.multiplyScalar(arcRadius)).toArray())
    }
    return { wingEndP: wEndP, wingEndQ: wEndQ, arcPoints: pts, anchorPoint: anchor }
  }, [n1, pt1, n2, pt2, wingLength, arcRadius])
  if (!wingEndP || !wingEndQ || arcPoints.length < 2) return null
  return <>
    <SolidLine start={anchorPoint} end={wingEndP} color={colors.P} lineWidth={2.5} opacity={0.9} />
    <SolidLine start={anchorPoint} end={wingEndQ} color={colors.Q} lineWidth={2.5} opacity={0.9} />
    <Line points={arcPoints} color={color} lineWidth={3} />
  </>
}

function SceneBackground({ color }) {
  const { scene } = useThree()
  useEffect(() => { scene.background = new THREE.Color(color) }, [color, scene])
  return null
}

function CaptureHelper({ captureRef, onCaptured }) {
  const { gl, scene, camera } = useThree()
  useEffect(() => {
    captureRef.current = () => {
      const prevRatio = gl.getPixelRatio()
      const prevBackground = scene.background
      const prevClearAlpha = gl.getClearAlpha()
      const canvas = gl.domElement
      const w = canvas.clientWidth
      const h = canvas.clientHeight
      scene.background = null
      gl.setClearAlpha(0)
      gl.setPixelRatio(4)
      gl.setSize(w, h, false)
      gl.render(scene, camera)
      canvas.toBlob((blob) => {
        if (!blob) return
        const url = URL.createObjectURL(blob)
        const a = document.createElement('a')
        a.href = url
        a.download = 'drifts-projection.png'
        a.click()
        URL.revokeObjectURL(url)
        onCaptured?.()
      }, 'image/png')
      gl.setPixelRatio(prevRatio)
      gl.setSize(w, h, false)
      scene.background = prevBackground
      gl.setClearAlpha(prevClearAlpha)
      gl.render(scene, camera)
    }
  }, [gl, scene, camera, captureRef, onCaptured])
  return null
}

// ── Scene ──
function Scene({ show, theme, colors, pPos, qPos, onDragP, onDragQ, orbitRef, captureRef, onCaptured }) {
  const [dragging, setDragging] = useState(false)

  const pVec = useMemo(() => v3(pPos), [pPos])
  const qVec = useMemo(() => v3(qPos), [qPos])
  const projP = useMemo(() => getProjections(pPos), [pPos])
  const projQ = useMemo(() => getProjections(qPos), [qPos])
  const nP = useMemo(() => computePlaneNormal(projP.xy, projP.xz, projP.yz), [projP])
  const nQ = useMemo(() => computePlaneNormal(projQ.xy, projQ.xz, projQ.yz), [projQ])
  const angleDeg = useMemo(() => (computeAngle(nP, nQ) * 180) / Math.PI, [nP, nQ])

  const handleDragStart = useCallback(() => {
    setDragging(true)
    if (orbitRef.current) orbitRef.current.enabled = false
  }, [orbitRef])
  const handleDragEnd = useCallback(() => {
    setDragging(false)
    if (orbitRef.current) orbitRef.current.enabled = true
  }, [orbitRef])

  return <>
    <CaptureHelper captureRef={captureRef} onCaptured={onCaptured} />
    <SceneBackground color={theme === 'dark' ? '#0f1117' : '#f0f0f4'} />
    <ambientLight intensity={theme === 'dark' ? 0.6 : 0.8} />
    <directionalLight position={[5, 5, 5]} intensity={theme === 'dark' ? 0.8 : 1.0} />
    <directionalLight position={[-3, 2, -3]} intensity={0.3} />

    {show.grid && <GridLines theme={theme} />}
    {show.grid && <Axes colors={colors} />}

    {show.points && <>
      <DraggablePoint position={pPos} color={colors.P} name="P"
        axisColors={{ x: colors.axisX, y: colors.axisY, z: colors.axisZ }}
        onDrag={onDragP} onDragStart={handleDragStart} onDragEnd={handleDragEnd} />
      <DraggablePoint position={qPos} color={colors.Q} name="Q"
        axisColors={{ x: colors.axisX, y: colors.axisY, z: colors.axisZ }}
        onDrag={onDragQ} onDragStart={handleDragStart} onDragEnd={handleDragEnd} />
      <SolidLine start={pVec} end={qVec} color={theme === 'dark' ? '#fff' : '#333'} lineWidth={1.5} opacity={0.3} />
    </>}

    {show.projections && <>
      <CoordPlane axis="xy" colors={colors} /><CoordPlane axis="xz" colors={colors} /><CoordPlane axis="yz" colors={colors} />
      <Text position={[1.5, 1.5, -0.15]} fontSize={0.16} color={colors.projXY} opacity={0.5}>XY plane</Text>
      <Text position={[1.5, -0.15, 1.5]} fontSize={0.16} color={colors.projXZ} opacity={0.5} rotation={[Math.PI/2,0,0]}>XZ plane</Text>
      <Text position={[-0.15, 1.5, 1.5]} fontSize={0.16} color={colors.projYZ} opacity={0.5} rotation={[0,Math.PI/2,0]}>YZ plane</Text>

      <ProjectionPoint position={projP.xy.toArray()} color={colors.projXY} label="P_xy" />
      <ProjectionPoint position={projP.xz.toArray()} color={colors.projXZ} label="P_xz" />
      <ProjectionPoint position={projP.yz.toArray()} color={colors.projYZ} label="P_yz" />
      <DashedConnection start={pVec} end={projP.xy} color={colors.P} />
      <DashedConnection start={pVec} end={projP.xz} color={colors.P} />
      <DashedConnection start={pVec} end={projP.yz} color={colors.P} />

      <ProjectionPoint position={projQ.xy.toArray()} color={colors.projXY} label="Q_xy" />
      <ProjectionPoint position={projQ.xz.toArray()} color={colors.projXZ} label="Q_xz" />
      <ProjectionPoint position={projQ.yz.toArray()} color={colors.projYZ} label="Q_yz" />
      <DashedConnection start={qVec} end={projQ.xy} color={colors.Q} />
      <DashedConnection start={qVec} end={projQ.xz} color={colors.Q} />
      <DashedConnection start={qVec} end={projQ.yz} color={colors.Q} />
    </>}

    {show.triangles && <>
      <SolidLine start={projP.xy} end={projP.xz} color={colors.P} lineWidth={2} opacity={0.8} />
      <SolidLine start={projP.xz} end={projP.yz} color={colors.P} lineWidth={2} opacity={0.8} />
      <SolidLine start={projP.yz} end={projP.xy} color={colors.P} lineWidth={2} opacity={0.8} />
      <TriangleFill p1={projP.xy} p2={projP.xz} p3={projP.yz} color={colors.planeP} opacity={0.3} />
      <SolidLine start={projQ.xy} end={projQ.xz} color={colors.Q} lineWidth={2} opacity={0.8} />
      <SolidLine start={projQ.xz} end={projQ.yz} color={colors.Q} lineWidth={2} opacity={0.8} />
      <SolidLine start={projQ.yz} end={projQ.xy} color={colors.Q} lineWidth={2} opacity={0.8} />
      <TriangleFill p1={projQ.xy} p2={projQ.xz} p3={projQ.yz} color={colors.planeQ} opacity={0.3} />
    </>}

    {show.planes && <>
      <PlaneQuad p1={projP.xy} p2={projP.xz} p3={projP.yz} color={colors.planeP} opacity={theme === 'dark' ? 0.2 : 0.1} size={5} />
      <PlaneQuad p1={projQ.xy} p2={projQ.xz} p3={projQ.yz} color={colors.planeQ} opacity={theme === 'dark' ? 0.2 : 0.1} size={5} />
    </>}

    {show.angle && <>
      <IntersectionLineViz n1={nP} pt1={projP.xy} n2={nQ} pt2={projQ.xy} color={colors.intersection} length={7} />
      <DihedralAngle n1={nP} pt1={projP.xy} n2={nQ} pt2={projQ.xy} color={colors.angle} colors={colors} />
      {(() => {
        const r = computeIntersectionLine(nP, projP.xy, nQ, projQ.xy)
        if (!r) return null
        return <Text position={r.point.clone().add(new THREE.Vector3(0, 0.6, 0)).toArray()}
          fontSize={0.25} color={colors.angle} fontWeight="bold" anchorX="center">
          {`\u03B8 = ${angleDeg.toFixed(1)}\u00B0`}
        </Text>
      })()}
    </>}

    <OrbitControls ref={orbitRef} enableDamping dampingFactor={0.08} minDistance={2} maxDistance={20} target={[1.5, 1.5, 1.5]} />
  </>
}

// ── Config ──
const STEP_PRESETS = [
  { label: 'Step 1', keys: ['grid', 'points'] },
  { label: 'Step 2', keys: ['grid', 'points', 'projections'] },
  { label: 'Step 3', keys: ['grid', 'points', 'projections', 'triangles'] },
  { label: 'Step 4', keys: ['grid', 'points', 'projections', 'triangles', 'planes'] },
  { label: 'Step 5', keys: ['grid', 'points', 'projections', 'triangles', 'planes', 'angle'] },
]

const TOGGLE_KEYS = [
  { key: 'grid',        label: 'Grid & Axes' },
  { key: 'points',      label: 'Points P & Q' },
  { key: 'projections', label: 'Projections' },
  { key: 'triangles',   label: 'Triangles' },
  { key: 'planes',      label: 'Extended Planes' },
  { key: 'angle',       label: 'Intersection & \u03B8' },
]

function getToggleColor(key, colors) {
  switch (key) {
    case 'grid': return '#64748b'
    case 'points': return colors.P
    case 'projections': return colors.projXY
    case 'triangles': return colors.P
    case 'planes': return '#c084fc'
    case 'angle': return colors.angle
    default: return '#fff'
  }
}

function makeStepInfo(p, q) {
  const pS = fmtCoord(p), qS = fmtCoord(q)
  const d = Math.sqrt((q[0]-p[0])**2 + (q[1]-p[1])**2 + (q[2]-p[2])**2)
  return [
    {
      title: 'Step 1: Points in 3D Space',
      html: `Two points <span class="math-P">P</span>${pS} and <span class="math-Q">Q</span>${qS} in 3-dimensional space.
        <span class="math-block">d(<span class="math-P">P</span>, <span class="math-Q">Q</span>) = ${d.toFixed(2)}</span>
        Drag the points to see how distance affects the projection geometry.`,
    },
    {
      title: 'Step 2: Project onto Coordinate Planes',
      html: `Each point is projected onto XY, XZ, YZ by dropping one coordinate:
        <span class="math-block">
          <span class="math-P">P</span>${pS} \u2192 <span class="math-P">P</span><sub>xy</sub>, <span class="math-P">P</span><sub>xz</sub>, <span class="math-P">P</span><sub>yz</sub><br/>
          <span class="math-Q">Q</span>${qS} \u2192 <span class="math-Q">Q</span><sub>xy</sub>, <span class="math-Q">Q</span><sub>xz</sub>, <span class="math-Q">Q</span><sub>yz</sub>
        </span>
        These lower-dimensional projections are what our network learns to produce.`,
    },
    {
      title: 'Step 3: Projection Triangles',
      html: `Each point's three projections form a triangle in 3D space.
        <span class="math-block">
          <span class="math-P">\u25B3<sub>P</sub></span> = {<span class="math-P">P</span><sub>xy</sub>, <span class="math-P">P</span><sub>xz</sub>, <span class="math-P">P</span><sub>yz</sub>}<br/>
          <span class="math-Q">\u25B3<sub>Q</sub></span> = {<span class="math-Q">Q</span><sub>xy</sub>, <span class="math-Q">Q</span><sub>xz</sub>, <span class="math-Q">Q</span><sub>yz</sub>}
        </span>
        The shape and size of each triangle depends on the point's position in 3D.`,
    },
    {
      title: 'Step 4: Extended Planes',
      html: `Each triangle determines a unique <em>projection plane</em> that extends infinitely through 3D space.
        <span class="math-block">
          <span class="math-P">Plane<sub>P</sub></span> through <span class="math-P">\u25B3<sub>P</sub></span><br/>
          <span class="math-Q">Plane<sub>Q</sub></span> through <span class="math-Q">\u25B3<sub>Q</sub></span>
        </span>
        The orientation of each plane encodes the <em>geometric structure</em> of that point's position.`,
    },
    {
      title: 'Step 5: Dihedral Angle',
      html: `The two projection planes intersect along a line. The <strong>dihedral angle <span class="math-theta">\u03B8</span></strong> between them measures how differently the two points project.
        <span class="math-block">
          Small <span class="math-theta">\u03B8</span> \u2192 similar projections \u2192 points are <em>close</em><br/>
          Large <span class="math-theta">\u03B8</span> \u2192 different projections \u2192 points are <em>far apart</em>
        </span>
        <strong>Why this matters:</strong> <span class="math-theta">\u03B8</span> lets us recover original high-dimensional distance relationships <em>using only lower-dimensional projections</em>. This is the core insight of DRIFTS \u2014 distances in the full space are preserved as angles between projection planes.`,
    },
  ]
}

// ── App ──
function App() {
  const [pPos, setPPos] = useState(PRESETS[0].p)
  const [qPos, setQPos] = useState(PRESETS[0].q)
  const [show, setShow] = useState({ grid: true, points: true, projections: false, triangles: false, planes: false, angle: false })
  const [activeStep, setActiveStep] = useState(0)
  const [activePreset, setActivePreset] = useState(0)
  const [theme, setTheme] = useState('dark')
  const [infoOpen, setInfoOpen] = useState(true)
  const [paletteIdx, setPaletteIdx] = useState(0)
  const [toast, setToast] = useState(null)
  const orbitRef = useRef()
  const captureRef = useRef(null)

  const colors = useMemo(() => getColors(paletteIdx), [paletteIdx])

  const projP = getProjections(pPos), projQ = getProjections(qPos)
  const nP = computePlaneNormal(projP.xy, projP.xz, projP.yz)
  const nQ = computePlaneNormal(projQ.xy, projQ.xz, projQ.yz)
  const angleDeg = (computeAngle(nP, nQ) * 180) / Math.PI
  const dist = Math.sqrt((qPos[0]-pPos[0])**2 + (qPos[1]-pPos[1])**2 + (qPos[2]-pPos[2])**2)

  const stepInfo = useMemo(() => makeStepInfo(pPos, qPos), [pPos, qPos])

  function applyStep(idx) {
    setActiveStep(idx)
    const next = {}
    TOGGLE_KEYS.forEach(t => { next[t.key] = STEP_PRESETS[idx].keys.includes(t.key) })
    setShow(next)
  }

  function applyPreset(idx) {
    setActivePreset(idx)
    setPPos([...PRESETS[idx].p])
    setQPos([...PRESETS[idx].q])
  }

  function toggle(key) {
    setActiveStep(-1)
    setShow(prev => ({ ...prev, [key]: !prev[key] }))
  }

  function handleDragP(pos) { setActivePreset(-1); setPPos(pos) }
  function handleDragQ(pos) { setActivePreset(-1); setQPos(pos) }

  function handleCapture() { captureRef.current?.() }

  function handleCaptured() {
    setToast('Image saved!')
    setTimeout(() => setToast(null), 2000)
  }

  const paletteVars = {
    '--color-P': colors.P,
    '--color-Q': colors.Q,
    '--color-angle': colors.angle,
  }

  return (
    <div className={`app-container ${theme}`} style={paletteVars}>
      <div className="controls">
        <div className="controls-header">
          <div>
            <h1>DRIFTS Projection</h1>
            <div className="subtitle">An Illustrative Example: 3D to 2D Projection</div>
          </div>
          <div className="header-actions">
            <button className="action-btn" onClick={handleCapture} title="Export high-resolution PNG">
              &#x2B07;
            </button>
            <button className="action-btn" onClick={() => setTheme(t => t === 'dark' ? 'light' : 'dark')}
              title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}>
              {theme === 'dark' ? '\u2600' : '\u263E'}
            </button>
          </div>
        </div>

        <div className="section-label">Steps</div>
        <div className="step-buttons">
          {STEP_PRESETS.map((s, i) => (
            <button key={i} className={`step-btn ${activeStep === i ? 'active' : ''}`} onClick={() => applyStep(i)}>{s.label}</button>
          ))}
        </div>

        <div className="section-label">Point Configurations</div>
        <div className="preset-buttons">
          {PRESETS.map((pr, i) => (
            <button key={i} className={`preset-btn ${activePreset === i ? 'active' : ''}`} onClick={() => applyPreset(i)}
              title={pr.desc}>{pr.label}</button>
          ))}
        </div>
        <div className="drag-hint">or drag points in the 3D view</div>

        <div className="section-label">Toggle Layers</div>
        <div className="toggle-list">
          {TOGGLE_KEYS.map(t => (
            <label key={t.key} className="toggle-item">
              <input type="checkbox" checked={show[t.key]} onChange={() => toggle(t.key)} />
              <span className="toggle-dot" style={{ background: show[t.key] ? getToggleColor(t.key, colors) : 'var(--toggle-off)' }} />
              <span className={show[t.key] ? 'toggle-label-on' : 'toggle-label-off'}>{t.label}</span>
            </label>
          ))}
        </div>

        <div className="section-label">Color Palette</div>
        <div className="palette-buttons">
          {PALETTES.map((pal, i) => (
            <button key={i} className={`palette-btn ${paletteIdx === i ? 'active' : ''}`}
              onClick={() => setPaletteIdx(i)} title={pal.name}>
              <span className="palette-dots">
                <span className="palette-swatch" style={{ background: pal.P }} />
                <span className="palette-swatch" style={{ background: pal.Q }} />
              </span>
              {pal.name}
            </button>
          ))}
        </div>
      </div>

      {/* Legend */}
      <div className="legend">
        <div className="legend-item"><div className="legend-dot" style={{ background: colors.P }} /><span>P {fmtCoord(pPos)}</span></div>
        <div className="legend-item"><div className="legend-dot" style={{ background: colors.Q }} /><span>Q {fmtCoord(qPos)}</span></div>
        <div className="legend-item legend-stat"><span>d = {dist.toFixed(2)}</span></div>
        {show.angle && <div className="legend-item legend-stat"><span>{'\u03B8'} = {angleDeg.toFixed(1)}{'\u00B0'}</span></div>}
        {show.projections && <>
          <div className="legend-item"><div className="legend-dot" style={{ background: colors.projXY }} /><span>XY proj.</span></div>
          <div className="legend-item"><div className="legend-dot" style={{ background: colors.projXZ }} /><span>XZ proj.</span></div>
          <div className="legend-item"><div className="legend-dot" style={{ background: colors.projYZ }} /><span>YZ proj.</span></div>
        </>}
        {show.angle && <>
          <div className="legend-item"><div className="legend-line" style={{ background: colors.intersection }} /><span>Intersection</span></div>
          <div className="legend-item"><div className="legend-line" style={{ background: colors.angle }} /><span>Dihedral angle</span></div>
        </>}
      </div>

      {/* Info panel */}
      <div className={`info-panel ${infoOpen ? '' : 'collapsed'}`}>
        <div className="info-header" onClick={() => setInfoOpen(o => !o)}>
          <h3>{activeStep >= 0 ? stepInfo[activeStep].title : 'Custom View'}</h3>
          <span className="info-toggle">{infoOpen ? '\u25BE' : '\u25B8'}</span>
        </div>
        {infoOpen && (
          <div className="info-content">
            {activeStep >= 0 ? <>
              <div className="info-body" dangerouslySetInnerHTML={{ __html: stepInfo[activeStep].html }} />
              {activeStep >= 4 && <div className="angle-value">{'\u03B8'} = {angleDeg.toFixed(1)}{'\u00B0'}</div>}
            </> : <>
              <p>Toggle layers on/off to explore. Use step presets for the guided walkthrough.</p>
              {show.angle && <div className="angle-value">{'\u03B8'} = {angleDeg.toFixed(1)}{'\u00B0'}</div>}
            </>}
          </div>
        )}
      </div>

      <Canvas camera={{ position: [8, 6, 8], fov: 45, near: 0.1, far: 100 }} dpr={[1, 2]}
        gl={{ antialias: true, alpha: true, preserveDrawingBuffer: true }}>
        <Scene show={show} theme={theme} colors={colors} pPos={pPos} qPos={qPos}
          onDragP={handleDragP} onDragQ={handleDragQ} orbitRef={orbitRef} captureRef={captureRef} onCaptured={handleCaptured} />
      </Canvas>

      {toast && <div className="toast">{toast}</div>}
    </div>
  )
}

export default App
