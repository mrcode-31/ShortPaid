import type { NextConfig } from "next";

const dev = process.env.NODE_ENV === "development";
const config: NextConfig = {
  // The API serves the exported files in production. In development, API calls go to the local server.
  ...(dev
    ? { rewrites: async () => [{ source: "/api/:path*", destination: "http://127.0.0.1:8000/api/:path*" }] }
    : { output: "export" as const }),
  images: { unoptimized: true },
};
export default config;
