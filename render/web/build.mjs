// Bundle the viewer into one minified module and stylesheet in the Python package.
import * as esbuild from 'esbuild';

await esbuild.build({
  entryPoints: { viewer: 'src/viewer.mjs' },
  outdir: '../src/mjnax_render/web',
  bundle: true,
  minify: true,
  format: 'esm',
  target: 'es2022',
  legalComments: 'eof',
  logLevel: 'info',
});
