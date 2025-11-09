/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  experimental: {
    optimizePackageImports: ["@tensorflow-models/coco-ssd", "@tensorflow/tfjs", "tesseract.js"]
  }
};

export default nextConfig;
