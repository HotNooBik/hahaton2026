import { Edges, OrbitControls } from '@react-three/drei';
import { Canvas, useThree, type ThreeEvent } from '@react-three/fiber';
import { useEffect, useMemo, useRef, type ComponentRef } from 'react';

import { deltaColorHex } from '@/domain/formatting';
import { computeFilterLayout3D, type HoveredElementInfo, type Vec3 } from '@/domain/filterGeometry';
import { useSimulatorStore } from '@/store/simulatorStore';

export type CameraPreset = 'iso' | 'top' | 'side' | 'front';

const CAMERA_POSITIONS: Record<CameraPreset, Vec3> = {
  iso: [-62, 54, 108],
  top: [0, 145, 0.01],
  side: [0, 12, 138],
  front: [-145, 22, 0],
};

const NO_RAYCAST = () => null;

interface CameraRigProps {
  preset: CameraPreset;
  resetNonce: number;
}

function CameraRig({ preset, resetNonce }: CameraRigProps) {
  const { camera, invalidate } = useThree();
  const controlsRef = useRef<ComponentRef<typeof OrbitControls> | null>(null);

  useEffect(() => {
    const pos = CAMERA_POSITIONS[preset];
    camera.position.set(pos[0], pos[1], pos[2]);
    camera.lookAt(0, 0, 0);
    if (controlsRef.current) {
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
    invalidate();
  }, [camera, invalidate, preset, resetNonce]);

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.08}
      minDistance={55}
      maxDistance={260}
    />
  );
}

interface FilterMeshGroupProps {
  onHoveringChange: (hovering: boolean) => void;
}

function FilterMeshGroup({ onHoveringChange }: FilterMeshGroupProps) {
  const params = useSimulatorStore((s) => s.params);
  const base = useSimulatorStore((s) => s.base);
  const exag = useSimulatorStore((s) => s.exag);
  const xray = useSimulatorStore((s) => s.xray);
  const activeParam = useSimulatorStore((s) => s.activeParam);
  const hoveredElement = useSimulatorStore((s) => s.hoveredElement);
  const requestParamSweep = useSimulatorStore((s) => s.requestParamSweep);
  const setHoveredElement = useSimulatorStore((s) => s.setHoveredElement);

  const layout = useMemo(() => computeFilterLayout3D(params, base, exag), [params, base, exag]);

  const handleOver = (e: ThreeEvent<PointerEvent>, info: HoveredElementInfo) => {
    e.stopPropagation();
    onHoveringChange(true);
    setHoveredElement(info);
  };

  const handleOut = (e: ThreeEvent<PointerEvent>, id: string) => {
    e.stopPropagation();
    const current = useSimulatorStore.getState().hoveredElement;
    if (current?.id === id) {
      onHoveringChange(false);
      setHoveredElement(null);
    }
  };

  const handleClick = (e: ThreeEvent<MouseEvent>, paramName: string) => {
    e.stopPropagation();
    requestParamSweep(paramName);
  };

  const resolveColor = (paramName: string, elementId: string): number => {
    if (hoveredElement?.id === elementId || activeParam === paramName) {
      return 0xf59e0b;
    }
    const delta = (params[paramName] ?? 0) - (base[paramName] ?? 0);
    return deltaColorHex(delta);
  };

  const allIrises = useMemo(
    () => [...layout.mainIrises, layout.endIris, ...layout.crossIrises],
    [layout.mainIrises, layout.endIris, layout.crossIrises],
  );

  return (
    <group>
      {/* Резонаторы (12 полостей) */}
      {layout.cavities.map((cav) => {
        const isHighlighted = activeParam === cav.paramName || hoveredElement?.id === cav.id;
        const color = resolveColor(cav.paramName, cav.id);
        const info: HoveredElementInfo = {
          id: cav.id,
          paramName: cav.paramName,
          titleRu: cav.titleRu,
          subtitleRu: cav.row === 0 ? 'Верхнее плечо (1–6)' : 'Нижнее плечо (12–7)',
        };
        return (
          <group key={cav.id}>
            <mesh
              position={cav.position}
              scale={cav.size}
              onPointerOver={(e) => handleOver(e, info)}
              onPointerOut={(e) => handleOut(e, cav.id)}
              onClick={(e) => handleClick(e, cav.paramName)}
            >
              <boxGeometry args={[1, 1, 1]} />
              <meshStandardMaterial
                color={color}
                transparent
                opacity={isHighlighted ? 0.72 : 0.38}
                roughness={0.35}
                metalness={0.15}
              />
              <Edges color={isHighlighted ? '#fde68a' : '#94a3b8'} threshold={15} />
            </mesh>

            {/* Наружный корпус волновода: не перехватывает raycast */}
            <mesh position={cav.position} scale={cav.shellSize} raycast={NO_RAYCAST}>
              <boxGeometry args={[1, 1, 1]} />
              <meshStandardMaterial
                color={0x475569}
                transparent
                opacity={xray ? 0.1 : 0.72}
                depthWrite={false}
                roughness={0.6}
                metalness={0.2}
              />
            </mesh>
          </group>
        );
      })}

      {/* Основные, торцевая и перекрёстные диафрагмы */}
      {allIrises.map((iris) => {
        const isHighlighted = activeParam === iris.paramName || hoveredElement?.id === iris.id;
        const color = resolveColor(iris.paramName, iris.id);
        const info: HoveredElementInfo = {
          id: iris.id,
          paramName: iris.paramName,
          titleRu: iris.titleRu,
          subtitleRu: iris.subtitleRu,
        };
        return (
          <mesh
            key={iris.id}
            position={iris.position}
            scale={iris.size}
            onPointerOver={(e) => handleOver(e, info)}
            onPointerOut={(e) => handleOut(e, iris.id)}
            onClick={(e) => handleClick(e, iris.paramName)}
          >
            <boxGeometry args={[1, 1, 1]} />
            <meshStandardMaterial
              color={color}
              transparent
              opacity={isHighlighted ? 0.96 : 0.85}
              roughness={0.3}
              metalness={0.25}
            />
            {isHighlighted ? <Edges color="#fef3c7" threshold={15} /> : null}
          </mesh>
        );
      })}

      {/* Порт 1 и Порт 2 */}
      {layout.ports.map((port) => (
        <mesh key={port.id} position={port.position} scale={port.size} raycast={NO_RAYCAST}>
          <boxGeometry args={[1, 1, 1]} />
          <meshStandardMaterial color={port.colorHex} transparent opacity={0.65} roughness={0.4} />
          <Edges color="#cbd5e1" threshold={15} />
        </mesh>
      ))}
    </group>
  );
}

interface Filter3DSceneProps {
  preset: CameraPreset;
  resetNonce: number;
  onHoveringChange: (hovering: boolean) => void;
}

export default function Filter3DScene({ preset, resetNonce, onHoveringChange }: Filter3DSceneProps) {
  return (
    <Canvas
      frameloop="demand"
      dpr={[1, 2]}
      camera={{ position: CAMERA_POSITIONS.iso, fov: 40, near: 0.1, far: 600 }}
      onPointerMissed={() => {
        onHoveringChange(false);
        useSimulatorStore.getState().setHoveredElement(null);
      }}
    >
      <ambientLight intensity={0.78} />
      <directionalLight position={[45, 70, 50]} intensity={1.0} />
      <directionalLight position={[-40, -30, -45]} intensity={0.32} />
      <gridHelper args={[180, 18, 0x1e293b, 0x111a2e]} position={[0, -6.5, 0]} raycast={NO_RAYCAST} />
      <FilterMeshGroup onHoveringChange={onHoveringChange} />
      <CameraRig preset={preset} resetNonce={resetNonce} />
    </Canvas>
  );
}
