#!/bin/bash

################################################################################
# Apache Spark Cluster Automated Setup Script (OPTIMIZED + FIXED)
#
# This script automates the complete setup of a 4-node Spark cluster on AWS EC2:
# - 1 Master node (100 GB disk)
# - 3 Worker nodes (100 GB disk each)
#
# Usage: ./setup-spark-cluster.sh <LAPTOP_IP>
#   LAPTOP_IP: Your laptop's public IP address (get from https://ipchicken.com/)
#
# Example: ./setup-spark-cluster.sh 123.45.67.89
#
# Logs are saved to: cluster-setup.log
#
# CHANGES IN THIS VERSION:
# - Parallel node setup for faster deployment
# - Added 100 GB EBS volumes to all nodes (fixes "No space left on device" errors)
# - Better error handling and verification
# - Automatic cleanup of local files
################################################################################

set -e  # Exit on any error

# Setup logging
LOG_FILE="cluster-setup-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "Logging to: $LOG_FILE"
echo "Started at: $(date)"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $(date '+%Y-%m-%d %H:%M:%S') - $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $(date '+%Y-%m-%d %H:%M:%S') - $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $(date '+%Y-%m-%d %H:%M:%S') - $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $(date '+%Y-%m-%d %H:%M:%S') - $1"
}

log_step() {
    echo ""
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}$1${NC}"
    echo -e "${GREEN}========================================${NC}"
}

# Trap errors and log them
trap 'log_error "Script failed at line $LINENO. Check $LOG_FILE for details."' ERR

# Check if laptop IP is provided
if [ $# -ne 1 ]; then
    log_error "Usage: $0 <LAPTOP_IP>"
    log_error "Example: $0 123.45.67.89"
    log_error "Get your laptop IP from https://ipchicken.com/"
    exit 1
fi

LAPTOP_IP=$1
log_info "Laptop IP: $LAPTOP_IP"

# Validate IP format
if ! [[ $LAPTOP_IP =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    log_error "Invalid IP address format: $LAPTOP_IP"
    exit 1
fi

################################################################################
# Part 1: Prerequisites
################################################################################

log_step "Part 1: Checking Prerequisites"

# Get EC2 instance public IP
log_info "Getting EC2 instance public IP..."
export MY_EC2_IP=$(curl -s https://checkip.amazonaws.com)
log_success "EC2 Instance IP: $MY_EC2_IP"

export MY_LAPTOP_IP=$LAPTOP_IP
log_success "Laptop IP: $MY_LAPTOP_IP"

# Set AWS region
export AWS_REGION=us-east-1
log_info "AWS Region: $AWS_REGION"

# Check AWS CLI
log_info "Checking AWS CLI..."
if ! command -v aws &> /dev/null; then
    log_error "AWS CLI not found. Please install it first."
    exit 1
fi
log_success "AWS CLI found: $(aws --version)"

# Check if cluster-files directory exists
if [ ! -d "cluster-files" ]; then
    log_error "cluster-files directory not found. Please run this script from the lab-spark-cluster directory."
    exit 1
fi
log_success "cluster-files directory found"

# Auto-detect IAM Instance Profile
log_info "Auto-detecting IAM Instance Profile..."

# Get IMDSv2 token for instance metadata access
TOKEN=$(curl -X PUT "http://169.254.169.254/latest/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 21600" -s 2>/dev/null)

if [ -n "$TOKEN" ]; then
    # Use IMDSv2 with token
    INSTANCE_ID=$(curl -H "X-aws-ec2-metadata-token: $TOKEN" -s http://169.254.169.254/latest/meta-data/instance-id 2>/dev/null)
else
    # Fallback to IMDSv1 (older method)
    INSTANCE_ID=$(curl -s http://169.254.169.254/latest/meta-data/instance-id 2>/dev/null)
fi

if [ -n "$INSTANCE_ID" ]; then
    log_info "Current instance ID: $INSTANCE_ID"

    # Get the IAM instance profile ARN from instance metadata
    PROFILE_ARN=$(aws ec2 describe-instances \
        --instance-ids $INSTANCE_ID \
        --query 'Reservations[0].Instances[0].IamInstanceProfile.Arn' \
        --output text \
        --region $AWS_REGION 2>/dev/null || echo "None")

    if [ "$PROFILE_ARN" != "None" ] && [ -n "$PROFILE_ARN" ]; then
        # Extract profile name from ARN (format: arn:aws:iam::account:instance-profile/profile-name)
        export IAM_INSTANCE_PROFILE=$(echo $PROFILE_ARN | awk -F'/' '{print $NF}')
        log_success "Detected IAM Instance Profile: $IAM_INSTANCE_PROFILE"
    else
        log_warn "No IAM Instance Profile detected on current instance"
        log_info "Attempting to find available instance profiles..."

        # Try to find any available instance profile
        AVAILABLE_PROFILE=$(aws iam list-instance-profiles \
            --query 'InstanceProfiles[0].InstanceProfileName' \
            --output text \
            --region $AWS_REGION 2>/dev/null || echo "None")

        if [ "$AVAILABLE_PROFILE" != "None" ] && [ -n "$AVAILABLE_PROFILE" ]; then
            export IAM_INSTANCE_PROFILE=$AVAILABLE_PROFILE
            log_warn "Using first available profile: $IAM_INSTANCE_PROFILE"
        else
            log_error "No IAM Instance Profile found. Cluster instances will launch without IAM role."
            log_error "S3 access may not work. Consider creating an instance profile with S3 access."
            export IAM_INSTANCE_PROFILE=""
        fi
    fi
else
    log_warn "Could not detect instance ID. Using default profile name."
    export IAM_INSTANCE_PROFILE="LabInstanceProfile"
fi

################################################################################
# Part 2: Create Security Group
################################################################################

log_step "Part 2: Creating Security Group"

SG_NAME="spark-cluster-sg-$(date +%s)"

# Check if security group with this pattern exists and delete it
log_info "Checking for existing security groups..."
EXISTING_SG=$(aws ec2 describe-security-groups \
  --filters "Name=group-name,Values=spark-cluster-sg-*" \
  --query 'SecurityGroups[0].GroupId' \
  --output text \
  --region $AWS_REGION 2>/dev/null || echo "None")

if [ "$EXISTING_SG" != "None" ] && [ "$EXISTING_SG" != "" ]; then
    log_warn "Found existing security group: $EXISTING_SG"
    log_info "Attempting to delete existing security group..."
    if aws ec2 delete-security-group --group-id $EXISTING_SG --region $AWS_REGION 2>/dev/null; then
        log_success "Deleted existing security group"
        sleep 2
    else
        log_warn "Could not delete existing security group (may be in use)"
    fi
fi

log_info "Creating security group..."
export SPARK_SG_ID=$(aws ec2 create-security-group \
  --group-name $SG_NAME \
  --description "Security group for Spark cluster" \
  --region $AWS_REGION \
  --query 'GroupId' \
  --output text)
log_success "Security Group ID: $SPARK_SG_ID"

# Wait a bit for security group to be ready
sleep 2

log_info "Configuring security group rules..."

# Allow all traffic within the security group
log_info "Allowing intra-cluster communication..."
aws ec2 authorize-security-group-ingress \
  --group-id $SPARK_SG_ID \
  --protocol -1 \
  --source-group $SPARK_SG_ID \
  --region $AWS_REGION > /dev/null
log_success "Intra-cluster communication enabled"

# Allow SSH from EC2 instance
log_info "Allowing SSH from EC2 instance ($MY_EC2_IP)..."
aws ec2 authorize-security-group-ingress \
  --group-id $SPARK_SG_ID \
  --protocol tcp \
  --port 22 \
  --cidr ${MY_EC2_IP}/32 \
  --region $AWS_REGION > /dev/null
log_success "SSH access from EC2 enabled"

# Allow SSH from laptop
log_info "Allowing SSH from laptop ($MY_LAPTOP_IP)..."
aws ec2 authorize-security-group-ingress \
  --group-id $SPARK_SG_ID \
  --protocol tcp \
  --port 22 \
  --cidr ${MY_LAPTOP_IP}/32 \
  --region $AWS_REGION > /dev/null
log_success "SSH access from laptop enabled"

# Allow Spark Web UI (8080) from EC2 instance
log_info "Allowing Spark Web UI access from EC2 instance..."
aws ec2 authorize-security-group-ingress \
  --group-id $SPARK_SG_ID \
  --protocol tcp \
  --port 8080 \
  --cidr ${MY_EC2_IP}/32 \
  --region $AWS_REGION > /dev/null
log_success "Spark Web UI access from EC2 enabled"

# Allow Spark Web UI (8080) from laptop
log_info "Allowing Spark Web UI access from laptop..."
aws ec2 authorize-security-group-ingress \
  --group-id $SPARK_SG_ID \
  --protocol tcp \
  --port 8080 \
  --cidr ${MY_LAPTOP_IP}/32 \
  --region $AWS_REGION > /dev/null
log_success "Spark Web UI access from laptop enabled"

# Allow Spark Application UI (4040) from EC2 instance
log_info "Allowing Spark Application UI access from EC2 instance..."
aws ec2 authorize-security-group-ingress \
  --group-id $SPARK_SG_ID \
  --protocol tcp \
  --port 4040 \
  --cidr ${MY_EC2_IP}/32 \
  --region $AWS_REGION > /dev/null
log_success "Spark Application UI access from EC2 enabled"

# Allow Spark Application UI (4040) from laptop
log_info "Allowing Spark Application UI access from laptop..."
aws ec2 authorize-security-group-ingress \
  --group-id $SPARK_SG_ID \
  --protocol tcp \
  --port 4040 \
  --cidr ${MY_LAPTOP_IP}/32 \
  --region $AWS_REGION > /dev/null
log_success "Spark Application UI access from laptop enabled"

################################################################################
# Part 3: Create SSH Key Pair
################################################################################

log_step "Part 3: Creating SSH Key Pair"

# Generate unique key name
KEY_NAME="spark-cluster-key-$(date +%s)"

# Check and delete existing key pairs with pattern
log_info "Checking for existing key pairs..."
EXISTING_KEYS=$(aws ec2 describe-key-pairs \
  --filters "Name=key-name,Values=spark-cluster-key-*" \
  --query 'KeyPairs[*].KeyName' \
  --output text \
  --region $AWS_REGION 2>/dev/null || echo "")

if [ -n "$EXISTING_KEYS" ]; then
    for KEY in $EXISTING_KEYS; do
        log_warn "Found existing key pair: $KEY"
        log_info "Deleting existing key pair..."
        aws ec2 delete-key-pair --key-name $KEY --region $AWS_REGION 2>/dev/null || true
        log_success "Deleted existing key pair: $KEY"
    done
fi

log_info "Creating new SSH key pair..."
export KEY_FILE="$KEY_NAME.pem"
aws ec2 create-key-pair \
  --key-name $KEY_NAME \
  --query 'KeyMaterial' \
  --output text \
  --region $AWS_REGION > $KEY_FILE
chmod 400 $KEY_FILE
log_success "SSH key pair created: $KEY_FILE"

# Save key name to config
export KEY_NAME=$KEY_NAME

################################################################################
# Part 4: Launch EC2 Instances
################################################################################

log_step "Part 4: Launching EC2 Instances"

# Ubuntu 22.04 LTS AMI for us-east-1
AMI_ID="ami-0e2c8caa4b6378d8c"
INSTANCE_TYPE="t3.large"

log_info "Launching master node (100 GB disk)..."
if [ -n "$IAM_INSTANCE_PROFILE" ]; then
    MASTER_INSTANCE_ID=$(aws ec2 run-instances \
      --image-id $AMI_ID \
      --instance-type $INSTANCE_TYPE \
      --key-name $KEY_NAME \
      --security-group-ids $SPARK_SG_ID \
      --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":100,"VolumeType":"gp3"}}]' \
      --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=spark-master},{Key=Role,Value=master}]' \
      --iam-instance-profile Name=$IAM_INSTANCE_PROFILE \
      --region $AWS_REGION \
      --query 'Instances[0].InstanceId' \
      --output text)
else
    MASTER_INSTANCE_ID=$(aws ec2 run-instances \
      --image-id $AMI_ID \
      --instance-type $INSTANCE_TYPE \
      --key-name $KEY_NAME \
      --security-group-ids $SPARK_SG_ID \
      --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":100,"VolumeType":"gp3"}}]' \
      --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=spark-master},{Key=Role,Value=master}]' \
      --region $AWS_REGION \
      --query 'Instances[0].InstanceId' \
      --output text)
fi
export MASTER_INSTANCE_ID
log_success "Master instance launched: $MASTER_INSTANCE_ID"

log_info "Launching worker nodes (100 GB disk each)..."
for i in 1 2 3; do
    log_info "Launching worker $i..."
    if [ -n "$IAM_INSTANCE_PROFILE" ]; then
        WORKER_ID=$(aws ec2 run-instances \
          --image-id $AMI_ID \
          --instance-type $INSTANCE_TYPE \
          --key-name $KEY_NAME \
          --security-group-ids $SPARK_SG_ID \
          --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":100,"VolumeType":"gp3"}}]' \
          --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=spark-worker-$i},{Key=Role,Value=worker}]" \
          --iam-instance-profile Name=$IAM_INSTANCE_PROFILE \
          --region $AWS_REGION \
          --query 'Instances[0].InstanceId' \
          --output text)
    else
        WORKER_ID=$(aws ec2 run-instances \
          --image-id $AMI_ID \
          --instance-type $INSTANCE_TYPE \
          --key-name $KEY_NAME \
          --security-group-ids $SPARK_SG_ID \
          --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":100,"VolumeType":"gp3"}}]' \
          --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=spark-worker-$i},{Key=Role,Value=worker}]" \
          --region $AWS_REGION \
          --query 'Instances[0].InstanceId' \
          --output text)
    fi
    eval "export WORKER${i}_INSTANCE_ID=$WORKER_ID"
    log_success "Worker $i launched: $WORKER_ID"
done

################################################################################
# Part 5: Wait for Instances and Get IPs
################################################################################

log_step "Part 5: Waiting for Instances to Initialize"

log_info "Waiting for all instances to be in running state..."
aws ec2 wait instance-running \
  --instance-ids $MASTER_INSTANCE_ID $WORKER1_INSTANCE_ID $WORKER2_INSTANCE_ID $WORKER3_INSTANCE_ID \
  --region $AWS_REGION
log_success "All instances are running"

log_info "Getting instance IP addresses..."

# Get Master IPs
MASTER_PUBLIC_IP=$(aws ec2 describe-instances \
  --instance-ids $MASTER_INSTANCE_ID \
  --query 'Reservations[0].Instances[0].PublicIpAddress' \
  --output text \
  --region $AWS_REGION)
export MASTER_PUBLIC_IP

MASTER_PRIVATE_IP=$(aws ec2 describe-instances \
  --instance-ids $MASTER_INSTANCE_ID \
  --query 'Reservations[0].Instances[0].PrivateIpAddress' \
  --output text \
  --region $AWS_REGION)
export MASTER_PRIVATE_IP

log_success "Master IPs - Public: $MASTER_PUBLIC_IP, Private: $MASTER_PRIVATE_IP"

# Get Worker IPs
for i in 1 2 3; do
    WORKER_ID_VAR="WORKER${i}_INSTANCE_ID"
    WORKER_ID=${!WORKER_ID_VAR}
    
    PUBLIC_IP=$(aws ec2 describe-instances \
      --instance-ids $WORKER_ID \
      --query 'Reservations[0].Instances[0].PublicIpAddress' \
      --output text \
      --region $AWS_REGION)
    eval "export WORKER${i}_PUBLIC_IP=$PUBLIC_IP"
    
    PRIVATE_IP=$(aws ec2 describe-instances \
      --instance-ids $WORKER_ID \
      --query 'Reservations[0].Instances[0].PrivateIpAddress' \
      --output text \
      --region $AWS_REGION)
    eval "export WORKER${i}_PRIVATE_IP=$PRIVATE_IP"
    
    log_success "Worker $i IPs - Public: $PUBLIC_IP, Private: $PRIVATE_IP"
done

################################################################################
# Part 6: Wait for SSH
################################################################################

log_step "Part 6: Waiting for SSH Access"

SSH_OPTS="-i $KEY_FILE -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=5 -o LogLevel=ERROR"

wait_for_ssh() {
    local IP=$1
    local NAME=$2
    local MAX_ATTEMPTS=30
    local ATTEMPT=1
    
    log_info "Waiting for SSH on $NAME ($IP)..."
    while [ $ATTEMPT -le $MAX_ATTEMPTS ]; do
        if ssh $SSH_OPTS ubuntu@$IP "echo 'SSH ready'" 2>/dev/null; then
            log_success "$NAME is ready"
            return 0
        fi
        ATTEMPT=$((ATTEMPT + 1))
        sleep 5
    done
    log_error "Timeout waiting for SSH on $NAME"
    return 1
}

wait_for_ssh $MASTER_PUBLIC_IP "Master"
wait_for_ssh $WORKER1_PUBLIC_IP "Worker 1"
wait_for_ssh $WORKER2_PUBLIC_IP "Worker 2"
wait_for_ssh $WORKER3_PUBLIC_IP "Worker 3"

################################################################################
# Part 7: Save Configuration
################################################################################

log_step "Part 7: Saving Configuration"

# Save cluster configuration
cat > cluster-config.txt <<EOF
# Spark Cluster Configuration
# Generated: $(date)

export AWS_REGION=$AWS_REGION
export KEY_NAME=$KEY_NAME
export KEY_FILE=$KEY_FILE
export SPARK_SG_ID=$SPARK_SG_ID
export IAM_INSTANCE_PROFILE=$IAM_INSTANCE_PROFILE

export MASTER_INSTANCE_ID=$MASTER_INSTANCE_ID
export MASTER_PUBLIC_IP=$MASTER_PUBLIC_IP
export MASTER_PRIVATE_IP=$MASTER_PRIVATE_IP

export WORKER1_INSTANCE_ID=$WORKER1_INSTANCE_ID
export WORKER1_PUBLIC_IP=$WORKER1_PUBLIC_IP
export WORKER1_PRIVATE_IP=$WORKER1_PRIVATE_IP

export WORKER2_INSTANCE_ID=$WORKER2_INSTANCE_ID
export WORKER2_PUBLIC_IP=$WORKER2_PUBLIC_IP
export WORKER2_PRIVATE_IP=$WORKER2_PRIVATE_IP

export WORKER3_INSTANCE_ID=$WORKER3_INSTANCE_ID
export WORKER3_PUBLIC_IP=$WORKER3_PUBLIC_IP
export WORKER3_PRIVATE_IP=$WORKER3_PRIVATE_IP
EOF

log_success "Configuration saved to cluster-config.txt"

# Create IP addresses file for easy sourcing
cat > cluster-ips.txt <<EOF
export MASTER_PRIVATE_IP=$MASTER_PRIVATE_IP
export MASTER_PUBLIC_IP=$MASTER_PUBLIC_IP
export WORKER1_PRIVATE_IP=$WORKER1_PRIVATE_IP
export WORKER1_PUBLIC_IP=$WORKER1_PUBLIC_IP
export WORKER2_PRIVATE_IP=$WORKER2_PRIVATE_IP
export WORKER2_PUBLIC_IP=$WORKER2_PUBLIC_IP
export WORKER3_PRIVATE_IP=$WORKER3_PRIVATE_IP
export WORKER3_PUBLIC_IP=$WORKER3_PUBLIC_IP
EOF

log_success "IP addresses saved to cluster-ips.txt"

# Create helper scripts
cat > ssh_to_master_node.sh <<EOF
#!/bin/bash
ssh -i $KEY_FILE ubuntu@$MASTER_PUBLIC_IP
EOF
chmod +x ssh_to_master_node.sh
log_success "Created helper script: ssh_to_master_node.sh"

################################################################################
# Part 8: Download and Extract Spark Locally
################################################################################

log_step "Part 8: Downloading Spark Locally"

SPARK_VERSION="3.4.4"
SPARK_ARCHIVE="spark-${SPARK_VERSION}-bin-hadoop3.tgz"
SPARK_LOCAL_PATH="/tmp/$SPARK_ARCHIVE"
SPARK_DIR="spark-${SPARK_VERSION}-bin-hadoop3"
SPARK_DIST_DIR="spark"

# Check if Spark already extracted locally
if [ -d "$SPARK_DIST_DIR" ]; then
    log_info "Spark directory already exists locally, skipping download"
else
    # Check if archive already downloaded
    if [ -f "$SPARK_LOCAL_PATH" ]; then
        log_info "Spark archive already downloaded"
    else
        log_info "Downloading Spark $SPARK_VERSION..."
        wget -q -O "$SPARK_LOCAL_PATH" "https://archive.apache.org/dist/spark/spark-${SPARK_VERSION}/$SPARK_ARCHIVE" || {
            log_error "Failed to download Spark"
            exit 1
        }
        log_success "Spark downloaded"
    fi

    # Extract locally
    log_info "Extracting Spark archive locally..."
    tar -xzf "$SPARK_LOCAL_PATH" || {
        log_error "Failed to extract Spark"
        exit 1
    }

    # Rename to final directory name
    mv "$SPARK_DIR" "$SPARK_DIST_DIR" || {
        log_error "Failed to rename Spark directory"
        exit 1
    }

    # Fix permissions
    chmod +x "$SPARK_DIST_DIR"/bin/* "$SPARK_DIST_DIR"/sbin/* 2>/dev/null || true
    
    log_success "Spark extracted locally: $SPARK_DIST_DIR"
fi

################################################################################
# Part 9: Copy Files and Spark to All Nodes (Parallel)
################################################################################

log_step "Part 9: Distributing Files to All Nodes"

# Copy cluster files
log_info "Copying cluster files to all nodes in parallel..."

_copy_files() {
    local NODE_NAME=$1
    local NODE_IP=$2
    ssh $SSH_OPTS ubuntu@$NODE_IP "mkdir -p ~/spark-cluster" 2>/dev/null
    scp -r $SSH_OPTS cluster-files/* ubuntu@$NODE_IP:~/spark-cluster/ 2>/dev/null
    scp $SSH_OPTS cluster-ips.txt ubuntu@$NODE_IP:~/spark-cluster/ 2>/dev/null
}

_copy_files "Master" $MASTER_PUBLIC_IP &
COPY_MASTER_PID=$!
_copy_files "Worker1" $WORKER1_PUBLIC_IP &
COPY_WORKER1_PID=$!
_copy_files "Worker2" $WORKER2_PUBLIC_IP &
COPY_WORKER2_PID=$!
_copy_files "Worker3" $WORKER3_PUBLIC_IP &
COPY_WORKER3_PID=$!

wait $COPY_MASTER_PID $COPY_WORKER1_PID $COPY_WORKER2_PID $COPY_WORKER3_PID
log_success "Cluster files copied to all nodes"

# Copy Spark directory to all nodes
log_info "Distributing Spark to all nodes in parallel..."

_copy_spark() {
    local NODE_NAME=$1
    local NODE_IP=$2
    scp -r $SSH_OPTS "$SPARK_DIST_DIR" ubuntu@$NODE_IP:~/ 2>/dev/null
    ssh $SSH_OPTS ubuntu@$NODE_IP 'chmod +x ~/spark/bin/* ~/spark/sbin/* 2>/dev/null' 2>/dev/null
}

_copy_spark "Master" $MASTER_PUBLIC_IP &
SPARK_MASTER_PID=$!
_copy_spark "Worker1" $WORKER1_PUBLIC_IP &
SPARK_WORKER1_PID=$!
_copy_spark "Worker2" $WORKER2_PUBLIC_IP &
SPARK_WORKER2_PID=$!
_copy_spark "Worker3" $WORKER3_PUBLIC_IP &
SPARK_WORKER3_PID=$!

wait $SPARK_MASTER_PID $SPARK_WORKER1_PID $SPARK_WORKER2_PID $SPARK_WORKER3_PID
log_success "Spark distributed to all nodes"

################################################################################
# Part 10: Setup Master and Worker Nodes (Parallel)
################################################################################

log_step "Part 10: Setting Up Master and Worker Nodes"

# Function to setup master
_setup_master() {
    log_info "Configuring master node..."
    
    ssh $SSH_OPTS ubuntu@$MASTER_PUBLIC_IP 'bash -s' <<'MASTER_SETUP'
set -e

# Wait for apt lock
WAIT_TIME=0
MAX_WAIT=180
while [ $WAIT_TIME -lt $MAX_WAIT ]; do
    if sudo apt update -qq 2>/dev/null; then
        break
    fi
    sleep 5
    WAIT_TIME=$((WAIT_TIME + 5))
done

sudo apt install -y openjdk-17-jdk-headless python3-pip python3-venv curl wget 2>&1 | grep -v "^Selecting\|^Preparing" || true

# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh 2>&1 | tail -3
export PATH="$HOME/.local/bin:$PATH"

# Setup Python environment
cd ~/spark-cluster
uv sync 2>&1 | tail -5

# Verify Spark exists (already copied via scp)
if [ ! -d ~/spark ]; then
    echo "ERROR: Spark directory not found"
    exit 1
fi

# Download AWS JARs
cd ~/spark/jars
wget -q https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-aws/3.3.4/hadoop-aws-3.3.4.jar
wget -q https://repo1.maven.org/maven2/com/amazonaws/aws-java-sdk-bundle/1.12.262/aws-java-sdk-bundle-1.12.262.jar

# Configure environment
cat >> ~/.bashrc <<'EOF'
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export SPARK_HOME=$HOME/spark
export PATH="$HOME/.local/bin:$PATH"
export PATH=$PATH:$SPARK_HOME/bin:$SPARK_HOME/sbin
export PYSPARK_PYTHON=/home/ubuntu/spark-cluster/.venv/bin/python
export PYSPARK_DRIVER_PYTHON=/home/ubuntu/spark-cluster/.venv/bin/python
export PS1="[MASTER] \u@\h:\w\$ "
EOF

source ~/.bashrc
echo "[Master Setup] Complete!"
MASTER_SETUP

    log_success "Master node configured"
}

# Function to setup worker
_setup_worker() {
    local WORKER_NUM=$1
    local WORKER_IP=$2
    
    log_info "Setting up Worker $WORKER_NUM..."
    
    ssh $SSH_OPTS ubuntu@$WORKER_IP "bash -s" $WORKER_NUM <<'WORKER_SETUP'
set -e

WORKER_NUM=$1

# Stagger apt operations to reduce contention
STAGGER=$((WORKER_NUM * 10))
sleep $STAGGER

# Wait for apt lock
WAIT_TIME=0
MAX_WAIT=180
while [ $WAIT_TIME -lt $MAX_WAIT ]; do
    if sudo apt update -qq 2>/dev/null; then
        break
    fi
    sleep 5
    WAIT_TIME=$((WAIT_TIME + 5))
done

sudo apt install -y openjdk-17-jdk-headless python3-pip python3-venv curl wget 2>&1 | grep -v "^Selecting\|^Preparing" || true

# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh 2>&1 | tail -3
export PATH="$HOME/.local/bin:$PATH"

# Setup Python environment (minimal for workers)
cd ~/spark-cluster
uv sync 2>&1 | tail -5

# Verify Spark exists (already copied via scp)
if [ ! -d ~/spark ]; then
    echo "ERROR: Spark directory not found"
    exit 1
fi

# Download AWS JARs
cd ~/spark/jars
wget -q https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-aws/3.3.4/hadoop-aws-3.3.4.jar
wget -q https://repo1.maven.org/maven2/com/amazonaws/aws-java-sdk-bundle/1.12.262/aws-java-sdk-bundle-1.12.262.jar

# Configure environment
cat >> ~/.bashrc <<EOF
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export SPARK_HOME=\$HOME/spark
export PATH="\$HOME/.local/bin:\$PATH"
export PATH=\$PATH:\$SPARK_HOME/bin:\$SPARK_HOME/sbin
export PYSPARK_PYTHON=/home/ubuntu/spark-cluster/.venv/bin/python
export PYSPARK_DRIVER_PYTHON=/home/ubuntu/spark-cluster/.venv/bin/python
export PS1="[WORKER-$WORKER_NUM] \u@\h:\w\$ "
EOF

source ~/.bashrc
echo "[Worker $WORKER_NUM Setup] Complete!"
WORKER_SETUP

    log_success "Worker $WORKER_NUM configured"
}

# Setup master and all workers in parallel
_setup_master &
MASTER_SETUP_PID=$!

_setup_worker 1 $WORKER1_PUBLIC_IP &
WORKER1_SETUP_PID=$!

_setup_worker 2 $WORKER2_PUBLIC_IP &
WORKER2_SETUP_PID=$!

_setup_worker 3 $WORKER3_PUBLIC_IP &
WORKER3_SETUP_PID=$!

# Wait for all setups to complete
log_info "Waiting for all nodes to complete setup..."
wait $MASTER_SETUP_PID $WORKER1_SETUP_PID $WORKER2_SETUP_PID $WORKER3_SETUP_PID || {
    log_error "Failed to setup one or more nodes"
    exit 1
}

log_success "All nodes configured"

################################################################################
# Part 11: Configure Spark
################################################################################

log_step "Part 11: Configuring Spark"

log_info "Configuring Spark on master node..."
ssh $SSH_OPTS ubuntu@$MASTER_PUBLIC_IP "bash -s" <<SPARK_CONFIG
set -e

source ~/spark-cluster/cluster-ips.txt

echo "[Spark Config] Creating spark-env.sh..."
cat > \$HOME/spark/conf/spark-env.sh <<EOF
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export SPARK_MASTER_HOST=\$MASTER_PRIVATE_IP
export SPARK_MASTER_PORT=7077
export PYSPARK_PYTHON=/home/ubuntu/spark-cluster/.venv/bin/python
export PYSPARK_DRIVER_PYTHON=/home/ubuntu/spark-cluster/.venv/bin/python
EOF

chmod +x \$HOME/spark/conf/spark-env.sh

echo "[Spark Config] Creating workers file..."
cat > \$HOME/spark/conf/workers <<EOF
\$WORKER1_PRIVATE_IP
\$WORKER2_PRIVATE_IP
\$WORKER3_PRIVATE_IP
EOF

echo "[Spark Config] Master configuration complete!"
SPARK_CONFIG

log_success "Master Spark configuration complete"

# Configure Spark on workers
for i in 1 2 3; do
    WORKER_IP_VAR="WORKER${i}_PUBLIC_IP"
    WORKER_IP=${!WORKER_IP_VAR}
    
    log_info "Configuring Spark on Worker $i..."
    
    ssh $SSH_OPTS ubuntu@$WORKER_IP 'bash -s' <<'WORKER_SPARK_CONFIG'
set -e

source ~/spark-cluster/cluster-ips.txt

cat > $HOME/spark/conf/spark-env.sh <<EOF
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export PYSPARK_PYTHON=/home/ubuntu/spark-cluster/.venv/bin/python
export PYSPARK_DRIVER_PYTHON=/home/ubuntu/spark-cluster/.venv/bin/python
EOF

chmod +x $HOME/spark/conf/spark-env.sh
WORKER_SPARK_CONFIG
    
    log_success "Worker $i Spark configuration complete"
done

log_success "All Spark configurations complete"

################################################################################
# Part 12: Setup SSH Keys
################################################################################

log_step "Part 12: Setting Up SSH Keys for Passwordless Access"

log_info "Copying SSH key to master node..."
ssh $SSH_OPTS ubuntu@$MASTER_PUBLIC_IP "mkdir -p ~/.ssh && chmod 700 ~/.ssh" 2>/dev/null
scp $SSH_OPTS $KEY_FILE ubuntu@$MASTER_PUBLIC_IP:~/.ssh/ 2>/dev/null
ssh $SSH_OPTS ubuntu@$MASTER_PUBLIC_IP "chmod 400 ~/.ssh/$KEY_FILE" 2>/dev/null
log_success "SSH key copied to master"

log_info "Generating SSH key on master..."
ssh $SSH_OPTS ubuntu@$MASTER_PUBLIC_IP 'bash -s' <<'SSH_SETUP'
if [ ! -f ~/.ssh/id_rsa ]; then
    ssh-keygen -t rsa -N "" -f ~/.ssh/id_rsa -q
fi
SSH_SETUP
log_success "SSH key generated on master"

# Get master's public key
MASTER_PUB_KEY=$(ssh $SSH_OPTS ubuntu@$MASTER_PUBLIC_IP "cat ~/.ssh/id_rsa.pub")

log_info "Adding master's key to authorized_keys on all workers..."
for WORKER_IP in $WORKER1_PUBLIC_IP $WORKER2_PUBLIC_IP $WORKER3_PUBLIC_IP; do
    ssh $SSH_OPTS ubuntu@$WORKER_IP "echo '$MASTER_PUB_KEY' >> ~/.ssh/authorized_keys" 2>/dev/null
done
log_success "Passwordless SSH configured"

################################################################################
# Part 13: Start and Verify Spark Cluster
################################################################################

log_step "Part 13: Starting and Verifying Spark Cluster"

log_info "Starting Spark master..."
ssh $SSH_OPTS ubuntu@$MASTER_PUBLIC_IP '$HOME/spark/sbin/start-master.sh' 2>/dev/null
sleep 5
log_success "Spark master started"

log_info "Verifying master process..."
if ! ssh $SSH_OPTS ubuntu@$MASTER_PUBLIC_IP 'jps | grep Master' 2>/dev/null; then
    log_error "Master process is not running!"
    exit 1
fi
log_success "Master process verified"

log_info "Starting Spark workers..."
ssh $SSH_OPTS ubuntu@$MASTER_PUBLIC_IP '$HOME/spark/sbin/start-workers.sh' 2>/dev/null
sleep 10
log_success "Spark workers started"

log_info "Verifying worker processes..."
WORKER_COUNT=0
for i in 1 2 3; do
    WORKER_IP_VAR="WORKER${i}_PUBLIC_IP"
    WORKER_IP=${!WORKER_IP_VAR}
    if ssh $SSH_OPTS ubuntu@$WORKER_IP 'jps | grep Worker' 2>/dev/null; then
        log_success "Worker $i process verified"
        WORKER_COUNT=$((WORKER_COUNT + 1))
    else
        log_warn "Worker $i process not detected"
    fi
done

if [ $WORKER_COUNT -lt 3 ]; then
    log_warn "Only $WORKER_COUNT/3 workers detected. Check Spark master UI for details."
else
    log_success "All 3 workers verified and running"
fi

################################################################################
# Cleanup: Delete Local Spark Archive
################################################################################

log_step "Part 14: Cleanup"

if [ -f "$SPARK_LOCAL_PATH" ]; then
    log_info "Deleting local Spark archive: $SPARK_LOCAL_PATH"
    rm -f "$SPARK_LOCAL_PATH"
    log_success "Local Spark archive cleaned up"
fi

################################################################################
# Final Summary
################################################################################

log_step "✓ Spark Cluster Setup Complete!"

echo ""
echo "=================================================="
echo "           CLUSTER INFORMATION"
echo "=================================================="
echo ""
echo "Master Node:"
echo "  Public IP:  $MASTER_PUBLIC_IP"
echo "  Private IP: $MASTER_PRIVATE_IP"
echo ""
echo "Worker Nodes:"
echo "  Worker 1: $WORKER1_PUBLIC_IP (private: $WORKER1_PRIVATE_IP)"
echo "  Worker 2: $WORKER2_PUBLIC_IP (private: $WORKER2_PRIVATE_IP)"
echo "  Worker 3: $WORKER3_PUBLIC_IP (private: $WORKER3_PRIVATE_IP)"
echo ""
echo "=================================================="
echo "           ACCESS INFORMATION"
echo "=================================================="
echo ""
echo "SSH to Master:"
echo "  ssh -i $KEY_FILE ubuntu@$MASTER_PUBLIC_IP"
echo ""
echo "Or use the helper script:"
echo "  ./ssh_to_master_node.sh"
echo ""
echo "Spark Master Web UI:"
echo "  http://$MASTER_PUBLIC_IP:8080"
echo ""
echo "Spark Application UI (when job running):"
echo "  http://$MASTER_PUBLIC_IP:4040"
echo ""
echo "=================================================="
echo "           CONFIGURATION FILES"
echo "=================================================="
echo ""
echo "Cluster configuration: cluster-config.txt"
echo "IP addresses: cluster-ips.txt"
echo "SSH key: $KEY_FILE"
echo ""
echo "=================================================="
echo "           NEXT STEPS"
echo "=================================================="
echo ""
echo "1. Access Spark Master Web UI to verify 3 workers are connected"
echo "2. SSH to master and run a test job:"
echo "   ssh -i $KEY_FILE ubuntu@$MASTER_PUBLIC_IP"
echo "   cd ~/spark-cluster"
echo "   source cluster-ips.txt"
echo "   uv run python nyc_tlc_problem1_cluster.py spark://\$MASTER_PRIVATE_IP:7077"
echo ""
echo "3. To stop the cluster later:"
echo "   ssh -i $KEY_FILE ubuntu@$MASTER_PUBLIC_IP '\$SPARK_HOME/sbin/stop-all.sh'"
echo ""
echo "4. To terminate all resources, use the cleanup script or:"
echo "   source cluster-config.txt"
echo "   aws ec2 terminate-instances --instance-ids \$MASTER_INSTANCE_ID \$WORKER1_INSTANCE_ID \$WORKER2_INSTANCE_ID \$WORKER3_INSTANCE_ID --region \$AWS_REGION"
echo "   aws ec2 delete-security-group --group-id \$SPARK_SG_ID --region \$AWS_REGION"
echo "   aws ec2 delete-key-pair --key-name \$KEY_NAME --region \$AWS_REGION"
echo ""
echo "=================================================="
echo "           LOG FILE"
echo "=================================================="
echo ""
echo "Full setup log saved to: $LOG_FILE"
echo "If you encounter issues, check this log file for detailed error messages."
echo ""
echo "=================================================="
echo "           SETUP SUMMARY"
echo "=================================================="
ELAPSED_MINUTES=$((SECONDS / 60))
ELAPSED_SECONDS=$((SECONDS % 60))
echo "Total setup time: $ELAPSED_MINUTES minutes $ELAPSED_SECONDS seconds"
echo "Completed at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=================================================="
echo ""
log_success "Setup script completed successfully!"