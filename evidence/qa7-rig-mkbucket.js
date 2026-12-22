const roots = ['/app/web', '/app', '/app/packages/shared', '/app/node_modules'];
let S3;
for (const r of roots) { try { S3 = require(require.resolve('@aws-sdk/client-s3', { paths: [r] })); break; } catch (e) {} }
if (!S3) { console.log('no sdk'); process.exit(2); }
const c = new S3.S3Client({ endpoint: 'http://minio:9000', region: 'auto', forcePathStyle: true, credentials: { accessKeyId: 'minio', secretAccessKey: process.env.LANGFUSE_S3_EVENT_UPLOAD_SECRET_ACCESS_KEY } });
c.send(new S3.CreateBucketCommand({ Bucket: 'langfuse' })).then(() => console.log('bucket created')).catch(e => console.log('err', e.name, e.message));
