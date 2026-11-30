import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { colormap } from "./colormap";
import type { Geometry, Vec3 } from "./data";

const LINE_COLOR = new THREE.Color("#c7d3df");
const EYE_COLOR = new THREE.Color("#6b7f94");
const RADIAL = 10;

/** ノットの3D表示。中心線をチューブにし、節点値で頂点色を付ける。 */
export class KnotScene {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(35, 1, 0.01, 1000);
  private controls: OrbitControls;
  private tube: THREE.Mesh<THREE.TubeGeometry, THREE.MeshStandardMaterial> | null = null;
  private eye: THREE.Mesh | null = null;
  private marker: THREE.Mesh | null = null;
  private geo: Geometry | null = null;

  constructor(private host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    host.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x1e2f42, 1.6));
    const key = new THREE.DirectionalLight(0xffffff, 1.4);
    key.position.set(5, 8, 10);
    this.scene.add(key);

    new ResizeObserver(() => this.resize()).observe(host);
    this.resize();
    this.renderer.setAnimationLoop(() => {
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    });
  }

  private resize(): void {
    const w = this.host.clientWidth || 1;
    const h = this.host.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  /** 形状を読み込み、カメラを結び目に合わせる */
  setGeometry(geo: Geometry): void {
    this.geo = geo;
    this.disposeMesh(this.eye);
    this.eye = null;
    if (geo.eye) {
      const torus = new THREE.TorusGeometry(geo.eye.ringRadiusMm, geo.eye.wireRadiusMm, 24, 96);
      torus.rotateY(Math.PI / 2); // リングを x=0 面に
      this.eye = new THREE.Mesh(
        torus,
        new THREE.MeshStandardMaterial({ color: EYE_COLOR, metalness: 0.6, roughness: 0.35 }),
      );
      this.scene.add(this.eye);
    }
    this.setShape(geo.points, null);
    this.frameCamera(geo);
  }

  /** 変形後の形状と節点値（0〜1 に正規化済み）で描き直す。values=null は単色 */
  setShape(points: Vec3[], values: number[] | null): void {
    if (!this.geo) return;
    const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p)));
    const segs = points.length - 1;
    const tube = new THREE.TubeGeometry(curve, segs, this.geo.diameterMm / 2, RADIAL, false);
    const colors = new Float32Array(tube.attributes.position.count * 3);
    for (let i = 0; i <= segs; i++) {
      const c = values ? colormap(values[i]) : [LINE_COLOR.r, LINE_COLOR.g, LINE_COLOR.b];
      for (let j = 0; j <= RADIAL; j++) colors.set(c, (i * (RADIAL + 1) + j) * 3);
    }
    tube.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    if (this.tube) {
      this.tube.geometry.dispose();
      this.tube.geometry = tube;
    } else {
      this.tube = new THREE.Mesh(
        tube,
        new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.45, metalness: 0.05 }),
      );
      this.scene.add(this.tube);
    }
  }

  /** 破断位置のマーカー（null で消す） */
  setMarker(p: Vec3 | null): void {
    this.disposeMesh(this.marker);
    this.marker = null;
    if (!p || !this.geo) return;
    const r = this.geo.diameterMm * 1.6;
    this.marker = new THREE.Mesh(
      new THREE.SphereGeometry(r, 24, 16),
      new THREE.MeshBasicMaterial({ color: 0xef5b3a, wireframe: true }),
    );
    this.marker.position.set(...p);
    this.scene.add(this.marker);
  }

  private frameCamera(geo: Geometry): void {
    // 結び目まわり（本線の長い直線部を除く）にカメラを合わせる
    const pts = geo.points.slice(Math.floor(geo.points.length * 0.2));
    const box = new THREE.Box3().setFromPoints(pts.map((p) => new THREE.Vector3(...p)));
    if (geo.eye) box.expandByPoint(new THREE.Vector3(0, -geo.eye.ringRadiusMm, 0));
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3()).length();
    this.controls.target.copy(center);
    this.camera.position.copy(center).add(new THREE.Vector3(0.35, 0.45, 1).normalize().multiplyScalar(size * 1.3));
    this.camera.near = size / 200;
    this.camera.far = size * 50;
    this.camera.updateProjectionMatrix();
  }

  private disposeMesh(m: THREE.Mesh | null): void {
    if (!m) return;
    this.scene.remove(m);
    m.geometry.dispose();
    (m.material as THREE.Material).dispose();
  }
}
